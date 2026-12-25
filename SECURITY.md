# Security

NoseKnows holds private notes and conversations, so reports are taken seriously. รายงานเป็นภาษาไทยได้

**Report it privately**: open the [Security tab](https://github.com/Boom-Vitt/noseknows/security) and choose *Report a vulnerability*. If that button is not there, open an issue that says only that you found a security problem, with no details, and we will arrange a private way to talk.

Please leave real notes, conversations and tokens out of the report.

Only the newest code on `main` gets fixes.

Especially worth reporting:

- A token on `mcp --http` reaching notes outside its scopes, or a request getting in without a token
- A web page reading or changing anything through the local servers
- Text leaving the computer without `--yes`
- Something in a note or transcript that runs code

Known limits, not vulnerabilities: scopes do not protect against programs on your own computer, and `[REDACTED]` only catches common secret shapes.
