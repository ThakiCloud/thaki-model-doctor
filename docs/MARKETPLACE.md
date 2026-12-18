# GitHub Marketplace listing

Status as of 2026-12-18: **the repository meets the listing requirements, but it is not listed yet.** Listing needs
steps that only a person with the right account role can take (below). Until then the action works as usual with
`uses: ThakiCloud/thaki-model-doctor@v0.2.0`; a Marketplace listing only adds discoverability.

Source: GitHub Docs, "Publishing actions in GitHub Marketplace"
(https://docs.github.com/en/actions/sharing-automations/creating-actions/publishing-actions-in-github-marketplace),
read on 2026-12-18.

## Requirements and where this repository stands

| Requirement (GitHub Docs) | Status |
|---|---|
| The repository is public | Yes |
| Exactly one action metadata file (`action.yml`) at the repository root | Yes |
| The `name` in `action.yml` is unique: not an existing Marketplace action, category, GitHub feature, or a user or organization name (unless that owner publishes) | `name: Thaki Model Doctor`. No Marketplace action with that name or slug was found (`/marketplace/actions/thaki-model-doctor` returned 404 on 2026-12-18), and there is no GitHub user or organization called `thaki-model-doctor`. GitHub runs the final check when the release is published. |
| `description` and `branding` (icon, color) in `action.yml` | Yes (`check-circle`, `green`) |
| A README that explains the action | Yes, [README.md](../README.md#github-actions) |
| The publisher accepted the GitHub Marketplace Developer Agreement | **Not done: needs a person** |
| Two-factor authentication on the publishing account | **Check: needs a person** |

## Steps that need a person

These cannot be done by an automated agent or a workflow token, and should not be: accepting an agreement is a legal
act on behalf of the organization.

1. **Accept the GitHub Marketplace Developer Agreement.** Only the repository owner or an owner of the ThakiCloud
   organization can accept it. GitHub shows the agreement the first time someone ticks the publish box in step 3.
   Read it and decide whether ThakiCloud agrees; nobody has accepted it on the organization's behalf.
2. **Enable 2FA** on the account that will publish, if it is not already on.
3. **Publish to the Marketplace from the release page:** open
   https://github.com/ThakiCloud/thaki-model-doctor/releases/tag/v0.2.0, choose *Edit*, tick
   **"Publish this Action to the GitHub Marketplace"**, choose a primary category (suggested: *Continuous
   integration*; secondary: *Testing* or *Code quality*), and choose *Update release*. Future releases show the same
   box when drafted.
4. Check the listing page (`https://github.com/marketplace/actions/thaki-model-doctor`) and the README rendering.

## Can `gh release create` publish to the Marketplace?

No. `gh release create --help` (gh 2.78.0) has no Marketplace option, and the GitHub Docs page above describes only
the web UI checkbox; there is no documented REST API field or CLI flag for it. The release workflow
(`.github/workflows/release.yml`) therefore creates the release and its assets, and the Marketplace box is ticked by a
person afterwards. Once a release is listed, later releases can be published the same way.
