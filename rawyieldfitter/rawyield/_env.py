"""Process-wide environment setup (ROOT, sys.path, logger), executed once on import.

The package is expected to sit in the directory that used to contain the old
single-file fitter, i.e. ``<dir>/rawyield/`` with ``<dir>/../utils`` and
``<dir>/../src`` holding ``utils.py`` and ``correlated_bkgs.py``.
"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # must be set before zfit/tensorflow are imported

_PKG_PARENT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
for _sub in ("utils", "src"):
    _path = os.path.join(_PKG_PARENT, "..", _sub)
    if _path not in sys.path:
        sys.path.append(_path)

import ROOT  # pylint: disable=import-error,wrong-import-position
from ROOT import RooFit, gStyle  # pylint: disable=import-error,no-name-in-module,wrong-import-position

gStyle.SetEndErrorSize(0)
ROOT.RooMsgService.instance().setGlobalKillBelow(RooFit.FATAL)
ROOT.gROOT.SetBatch(True)

from pathlib import Path

# # Load custom RooFit PDFs
# _PDF_DIR = Path(__file__).resolve().parent / "pdfs"
# _PDF_SOURCE = _PDF_DIR / "RooGaussExpTails.cxx"

# if not hasattr(ROOT, "RooGaussExpTails"):
#     if not _PDF_SOURCE.exists():
#         raise FileNotFoundError(
#             f"Custom RooFit PDF source not found: {_PDF_SOURCE}"
#         )

#     ROOT.gSystem.AddIncludePath(f"-I{_PDF_DIR}")

#     _compile_result = ROOT.gSystem.CompileMacro(
#         str(_PDF_SOURCE), "kO"
#     )

#     if not _compile_result or not hasattr(ROOT, "RooGaussExpTails"):
#         raise RuntimeError(
#             "Could not compile/load custom RooGaussExpTails PDF"
#         )

from utils import logger  # pylint: disable=import-error,wrong-import-position,unused-import
