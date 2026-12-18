# Release Process

This document describes how to release a new version of himalaya.

## Prerequisites

- Push access to the main repository
- Maintainer access to create GitHub releases
- The `pypi` environment must be configured with trusted publishing (done by repository admins)

## Simplified Release Process

Version numbers are automatically derived from git tags using `setuptools-scm`. You no longer need to manually edit version files.

### Steps

#### 1. Update the Changelog

Before tagging a release, always update `doc/changelog.rst` on `main`:

1. Move (or add) the release entries under a new `Version X.Y.Z` heading with the release month and year (e.g., `(*December 2026*)`), matching the existing formatting.
2. Keep an empty `Development Version` section at the top for future changes.
3. Commit and merge the `doc/changelog.rst` update into `main` before creating the release tag.

#### 2. Create a GitHub Release

1. Go to https://github.com/gallantlab/himalaya/releases
2. Click "Draft a new release"
3. Click "Choose a tag" and type a new tag name following semantic versioning (e.g., `v0.4.12`)
4. Click "Create new tag: vX.Y.Z on publish"
5. Set the release title (e.g., "Version 0.4.12")
6. Use "Generate release notes" to auto-populate from merged PRs, or write custom notes
7. Click "Publish release"

That's it! The GitHub Actions workflow will automatically:
- Detect the new release event
- Checkout the code with full git history
- Use `setuptools-scm` to derive the version from the git tag
- Build the source distribution and wheel
- Publish to PyPI (from the `pypi` environment)

#### 3. Verify the Release

- Check that the GitHub Actions workflow completed successfully
- Verify the package appears on PyPI: https://pypi.org/project/himalaya/
- Test installing the new version: `pip install --upgrade himalaya`

## Versioning

- Version numbers are automatically derived from git tags by `setuptools-scm`
- Release versions: `vX.Y.Z` (e.g., `v0.4.12`) → published as `X.Y.Z` on PyPI
- Development versions between releases: `X.Y.Z.devN` (automatically generated)
- Use semantic versioning: MAJOR.MINOR.PATCH

## Troubleshooting

### Build fails due to shallow clone

The workflow uses `fetch-depth: 0` to ensure full git history is available for `setuptools-scm`. If builds fail with version detection errors, check that this setting is present in the workflow.

### Version number is incorrect

`setuptools-scm` derives versions from git tags. Ensure:
- Tags follow the format `vX.Y.Z` or `X.Y.Z`
- Tags are annotated tags (created with `git tag -a`)
- The repository has at least one tag

### Publishing fails

Check that:
- The `pypi` environment is configured in the repository settings
- Trusted publishing is configured for this repository on PyPI
- The workflow has the necessary permissions (`id-token: write`)
