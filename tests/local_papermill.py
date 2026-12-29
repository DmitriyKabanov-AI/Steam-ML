"""Papermill engine for isolated environments without ZMQ. One interpreter per file."""

import sys
import traceback

import papermill
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from nbformat.v4 import new_output
from papermill.engines import Engine, papermill_engines


class LocalPython(Engine):
    @classmethod
    def execute_managed_notebook(cls, nb_man, kernel_name, **kwargs):
        shell = InteractiveShell.instance()
        for i, cell in enumerate(nb_man.nb.cells):
            nb_man.cell_start(cell, i)
            try:
                if cell.cell_type != "code":
                    continue
                with capture_output() as capture:
                    result = shell.run_cell(cell.source, store_history=True)
                cell.execution_count = result.execution_count
                for name in ("stdout", "stderr"):
                    if getattr(capture, name):
                        cell.outputs.append(new_output("stream", name=name, text=getattr(capture, name)))
                for item in capture.outputs:
                    cell.outputs.append(new_output("display_data", data=item.data, metadata=item.metadata))
                result.raise_error()
            except Exception as exc:
                cell.outputs.append(
                    new_output(
                        "error",
                        ename=type(exc).__name__,
                        evalue=str(exc),
                        traceback=traceback.format_exc().splitlines(),
                    )
                )
                nb_man.cell_exception(cell, i)
                raise
            finally:
                nb_man.cell_complete(cell, i)


if __name__ == "__main__":
    papermill_engines.register("isolated-python", LocalPython)
    papermill.execute_notebook(
        sys.argv[1], sys.argv[2], engine_name="isolated-python", progress_bar=False, kernel_name="python3"
    )
