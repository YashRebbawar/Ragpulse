# Helios Analytics Information Security Policy

Version 4.2, effective 1 March 2026. Owner: Security Engineering.

## Scope

This policy applies to every employee, contractor and service account that accesses Helios Analytics production systems, customer data, or source code repositories.

## Authentication

All employees must use multi-factor authentication (MFA) for every internal application. Hardware security keys (FIDO2) are mandatory for engineers with production access. SMS-based one-time codes are not an approved second factor.

Passwords must be at least 14 characters long. Passwords are rotated only after a suspected compromise; scheduled rotation is not required. Password managers approved by Security Engineering are 1Password and Bitwarden.

## Access control

Production access is granted on a just-in-time basis through the Gatekeeper portal. A production access grant expires automatically after 8 hours. Every grant requires approval from an on-call engineering manager.

Access reviews are performed quarterly. Managers must certify the access of each direct report within 10 business days of the review start. Accounts that are not certified are suspended.

## Data classification

Helios Analytics classifies data into four levels: Public, Internal, Confidential and Restricted. Customer datasets and authentication secrets are Restricted. Restricted data must be encrypted at rest with AES-256 and in transit with TLS 1.3.

Restricted data may never be copied to personal devices or to unmanaged cloud storage.

## Vulnerability management

Critical vulnerabilities must be remediated within 7 days of discovery. High severity vulnerabilities must be remediated within 30 days. Medium severity vulnerabilities must be remediated within 90 days.

Dependency scanning runs on every pull request. External penetration tests are performed twice a year by an independent firm.

## Security training

All staff complete security awareness training during onboarding and annually afterwards. Engineers additionally complete secure coding training every year. Phishing simulations are run monthly.
