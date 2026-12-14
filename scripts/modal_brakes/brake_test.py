"""Operator-run CPU sleep for a manual #367 app-stop drill."""

import os


def main():
    if os.getenv("I_APPROVED_PAID_RUN") != "yes":
        raise PermissionError("brake drill requires I_APPROVED_PAID_RUN=yes")
    sleeper.remote()


# A normal import must not even construct a Modal app. The CLI discovers the
# app only when the operator explicitly enables the drill.
if os.getenv("I_APPROVED_PAID_RUN") == "yes":
    import modal

    app = modal.App("r0-367-brake-test")

    @app.function(cpu=1, gpu=None, timeout=360, serialized=True)
    def sleeper():
        import time

        print("CPU drill started. Stop r0-367-brake-test now.", flush=True)
        time.sleep(300)
        print("Sleep completed. The kill switch was not demonstrated.", flush=True)

    main = app.local_entrypoint()(main)
