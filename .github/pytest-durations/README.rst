pytest-split durations
=======================

This directory holds the `pytest-split
<https://github.com/jerry-git/pytest-split>`_ test duration database for
Ubuntu CI (``ubuntu/.test_durations``), used to divide the test suite
evenly between the 5 parallel jobs in ``pytest_ubuntu.yml``.

It is stored here, in this repository, rather than in the separate
``lanl/scico-data`` repository (where it previously lived, compressed, as
``data/pytest/durations_ubuntu.bz2``): the data is small and changes
rarely, and keeping it here lets ``update_pytest_durations.yml`` commit a
regenerated copy directly (via a pull request) rather than needing write
access to a second repository.

Encoding
--------

The file is named ``.test_durations``, matching ``pytest-split``'s own
default output filename, and is **base64(bz2)-encoded**, not plain JSON.
Both parts of that matter:

- ``.github/isbin.sh`` (part of the ``check files`` CI workflow) rejects
  any added file over 64KB, *except* one named exactly
  ``.test_durations``, and separately rejects any file that looks
  binary. The durations data itself is comfortably under 64KB once
  bzip2-compressed (uncompressed JSON is not: it is close to 500KB), but
  compressed binary data fails the binary-file check. Base64-encoding the
  compressed data keeps it plain ASCII text, so it passes both checks,
  without needing to weaken the general "no binary blobs in this
  repository" policy that ``isbin.sh`` otherwise enforces.
- Storing it uncompressed was tried first and seemed simpler, but
  measured badly: compressing the current snapshot alone shrinks it from
  ~500KB to ~50KB (bz2) or ~66KB (base64(bz2)), and a repo-history
  simulation of 10 successive regenerations packed to ~739KB uncompressed
  vs. ~496KB base64(bz2)-encoded — compression wins even accounting for
  git's own delta compression between similar revisions.

To decode it manually::

    base64 -d .github/pytest-durations/ubuntu/.test_durations | bzcat > durations.json

To encode a freshly generated ``durations.json`` back::

    bzip2 -9 -c durations.json | base64 > .github/pytest-durations/ubuntu/.test_durations

In practice, neither of these needs to be done by hand: ``pytest_ubuntu.yml``
decodes it automatically before use, and ``update_pytest_durations.yml``
(see ``docs/source/contributing.rst``) encodes it automatically when
regenerating it.

Other compression options (xz, zstd at maximum settings, and brotli) were
also compared on this data; bzip2 already beats xz and zstd here, and
brotli's small further improvement (~2%) was not judged worth adding a new
dependency for.

There is no equivalent file here for MacOS CI, which now runs on CircleCI
as a single, unsplit job rather than using `pytest-split` (see
``.circleci/config.yml``).
