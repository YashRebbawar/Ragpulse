# Incident Response Runbook

Maintained by the Site Reliability Engineering (SRE) team. Last reviewed January 2026.

## Severity levels

SEV1: complete outage of the Helios platform or confirmed data breach. SEV1 incidents require an incident commander within 5 minutes and status page updates every 30 minutes.

SEV2: major feature unavailable or severe performance degradation affecting more than 20 percent of customers. Status page updates are posted every 60 minutes.

SEV3: minor feature degradation with a workaround available. SEV3 incidents are handled during business hours.

## Roles

The incident commander (IC) coordinates the response and owns decisions. The communications lead updates the status page and customer success. The operations lead executes technical mitigation steps.

## Response process

1. Acknowledge the page in PagerDuty within 5 minutes.
2. Open an incident channel in Slack named after the incident ID, for example inc-2041.
3. Assign the incident commander, communications lead and operations lead.
4. Mitigate customer impact first; root cause analysis comes later.
5. Declare the incident resolved once metrics have been stable for 30 minutes.

## Postmortems

A blameless postmortem is mandatory for every SEV1 and SEV2 incident. The postmortem document must be published within 5 business days after resolution. Action items from postmortems are tracked in Jira with the label postmortem-action and must have an owner and a due date.

## Data breach handling

If customer personal data is involved, the incident commander must notify the Data Protection Officer immediately. Regulators are notified within 72 hours of becoming aware of a personal data breach, in line with GDPR requirements.
