"""Generate the binary sample documents (PDF and DOCX) of the bundled knowledge base.

The PDF writer is intentionally minimal (Helvetica text, one content stream per
page) so the project needs no PDF-authoring dependency; pypdf extracts it.

Usage: python -m scripts.sample_docs
"""

from __future__ import annotations

from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "documents"


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_minimal_pdf(path: Path, pages: list[list[str]], title: str = "") -> None:
    """Write a valid PDF where each page is a list of text lines."""
    objects: list[bytes] = []
    page_ids = []
    font_id = 3
    next_id = 4
    content_objs: list[tuple[int, bytes]] = []
    page_objs: list[tuple[int, bytes]] = []
    for lines in pages:
        content_id, page_id = next_id, next_id + 1
        next_id += 2
        ops = ["BT", "/F1 11 Tf", "14 TL", "50 780 Td"]
        for line in lines:
            ops.append(f"({_escape(line)}) Tj T*")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        content_objs.append((content_id, b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream"))
        page_objs.append(
            (
                page_id,
                (
                    f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] "
                    f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>"
                ).encode(),
            )
        )
        page_ids.append(page_id)
    info_id = next_id
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects_by_id: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode(),
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        info_id: f"<< /Title ({_escape(title)}) /Author (Helios Analytics) >>".encode(),
    }
    for oid, body in content_objs + page_objs:
        objects_by_id[oid] = body
    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for oid in sorted(objects_by_id):
        offsets[oid] = len(out)
        out += f"{oid} 0 obj\n".encode() + objects_by_id[oid] + b"\nendobj\n"
    xref = len(out)
    count = max(objects_by_id) + 1
    out += f"xref\n0 {count}\n".encode() + b"0000000000 65535 f \n"
    for oid in range(1, count):
        out += f"{offsets[oid]:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {count} /Root 1 0 R /Info {info_id} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    objects.clear()
    path.write_bytes(bytes(out))


ONBOARDING_PAGES = [
    [
        "Helios Customer Onboarding Guide",
        "",
        "Step 1. Workspace setup. A workspace administrator creates the workspace and invites users.",
        "Enterprise customers are assigned a named technical account manager during the kickoff call.",
        "The kickoff call takes place within 3 business days of contract signature.",
        "",
        "Step 2. Data connection. Customers connect a data source such as Snowflake, PostgreSQL or Amazon S3.",
        "Data connections use read-only credentials. Credentials are stored in the Helios secrets vault.",
        "The initial data sync for datasets under 100 GB usually completes within 2 hours.",
    ],
    [
        "Step 3. Dashboards. The onboarding team builds the first three dashboards together with the customer.",
        "Customers receive a 90 minute training session for workspace administrators.",
        "",
        "Step 4. Go-live review. The go-live review happens 30 days after kickoff.",
        "During the review the technical account manager checks adoption metrics and open support tickets.",
        "Customers that complete onboarding within 45 days receive a free health check after 6 months.",
    ],
]


def write_architecture_docx(path: Path) -> None:
    import docx

    document = docx.Document()
    document.core_properties.title = "Helios Data Platform Architecture"
    document.core_properties.author = "Platform Engineering"
    document.add_heading("Helios Data Platform Architecture", level=1)
    paragraphs = [
        "The Helios platform ingests customer data through connectors into a staging area in Amazon S3.",
        "The ingestion service is written in Go and processes about 2 billion events per day.",
        "Transformations run on Apache Spark clusters orchestrated by Apache Airflow.",
        "The query engine is based on Trino and serves interactive analytics queries.",
        "Query results are cached in Redis for 24 hours to reduce warehouse load.",
        "The web application is built with React and TypeScript, and the backend API uses Python and FastAPI.",
        "All services run on Kubernetes (Amazon EKS) and are deployed with Argo CD using GitOps.",
        "The platform's disaster recovery objective is a recovery time objective (RTO) of 4 hours and a "
        "recovery point objective (RPO) of 15 minutes.",
    ]
    for text in paragraphs:
        document.add_paragraph(text)
    table = document.add_table(rows=3, cols=2)
    rows = [
        ("Component", "Owner team"),
        ("Ingestion service", "Data Platform"),
        ("Query engine", "Query Team"),
    ]
    for r, (a, b) in enumerate(rows):
        table.cell(r, 0).text = a
        table.cell(r, 1).text = b
    document.save(str(path))


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    write_minimal_pdf(DOCS_DIR / "customer_onboarding_guide.pdf", ONBOARDING_PAGES, "Helios Customer Onboarding")
    write_architecture_docx(DOCS_DIR / "platform_architecture.docx")
    print(f"Sample documents written to {DOCS_DIR}")


if __name__ == "__main__":
    main()
