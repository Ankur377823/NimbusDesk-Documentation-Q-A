# NimbusDesk Release Notes - Version 3.2
**Document ID:** KB-REL-004 | **Release date:** 2026-01-20

## New features
- **Single Sign-On (SAML 2.0)** is now available on Pro and Enterprise plans.
- **Audit log export** to CSV from Admin Console > Security.
- **Dark mode** for the web app.

## Changes
- **API rate limits increased:** Pro plan is now **2,000 requests per minute**; Enterprise plan is now **10,000 requests per minute**. Starter is unchanged.
- Maximum single file upload raised from 100 MB to **250 MB** on Pro and Enterprise.
- Webhook endpoint limit per workspace raised from 10 to **25**.

## Deprecations
- The legacy `/v1/reports` API endpoint is deprecated and will be removed in version 4.0.

## Known issues
- CSV audit exports larger than 100,000 rows may time out. Workaround: export by date range.
