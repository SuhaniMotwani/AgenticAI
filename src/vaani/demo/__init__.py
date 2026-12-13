"""Demo backend (inference side only): engine updates -> JSON -> a local browser page.

- ``vaani.demo.adapter``: one JSON-safe dict per engine update (schema in docs/DEMO.md), the
  engine / replay / fixture producers and the session recorder.
- ``vaani.demo.server``: a stdlib HTTP server on 127.0.0.1 with a server-sent-events stream.

Nothing here imports training-only code, ASR or transcripts, and nothing here computes a
safety state or action: those come only from the safety layer (src/vaani/safety/).
"""
