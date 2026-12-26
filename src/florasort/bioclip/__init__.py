"""Local BioCLIP support (owner D): hardware detection, model registry / downloads, the managed
worker runtime, the worker client and the engine facade used by the pipeline and the library.

The main process never imports torch / open_clip: everything model-related runs in an external
Python (``src/pbi_worker``) spoken to over JSON lines (see client.py). Modules here only need the
standard library, numpy and requests.

    hardware.py  detect() / recommend()                     GPU, RAM, disk -> suggested model
    download.py  download()                                 resumable multi-mirror downloader
    tol.py       build_plant_subset() / TolIndex            Tree-of-Life plant columns (fp16)
    models.py    ModelManager                               resources/models.json + models\\<id>
    runtime.py   RuntimeManager                             worker Python: env / config / managed uv venv
    client.py    WorkerClient                               subprocess + protocol
    engine.py    BioclipEngine                              embeddings (cached), ToL ranking, label matrices
"""
