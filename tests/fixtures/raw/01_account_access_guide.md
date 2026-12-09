# NimbusDesk Account Access Guide
**Document ID:** KB-ACC-001 | **Version:** 3.1 | **Last updated:** 2026-03-10

## 1. Creating an account
Workspace admins invite users from **Admin Console > Users > Invite**. Invited users receive an email with a sign-up link that is valid for **72 hours**.

## 2. Password rules
Passwords must be at least **12 characters** and include one uppercase letter, one number and one symbol. Passwords expire every **90 days** for standard workspaces.

## 3. Resetting a password
Select **Forgot password** on the sign-in page. A reset link is emailed to the registered address and expires after **24 hours**. If the link expires, request a new one. After 5 failed sign-in attempts the account is locked for 15 minutes.

## 4. Multi-factor authentication (MFA)
MFA is mandatory for all Admin and Billing Manager roles. Supported methods: authenticator app (TOTP) and hardware security key. SMS codes are **not** supported.

## 5. Roles
| Role | Can manage users | Can view invoices | Can change plan |
|---|---|---|---|
| Owner | Yes | Yes | Yes |
| Admin | Yes | No | No |
| Billing Manager | No | Yes | Yes |
| Member | No | No | No |

## 6. Recovering a locked workspace
If the Owner loses access to MFA, contact Support with the workspace ID and a signed identity verification form. Recovery takes up to **3 business days**.
