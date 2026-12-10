"""Optional rendered-PDF geometry audit with an explicit unavailable state."""
import importlib.util
from publication_support.audit_figure_collisions import audit_pdf as _audit_pdf
from publication_support.audit_figure_collisions import exit_code as _exit_code

def audit_pdf(path, *args, **kwargs):
    if importlib.util.find_spec('pymupdf') is None and importlib.util.find_spec('fitz') is None:
        return {'verdict':'UNAVAILABLE','auditable':False,
                'reason':'Optional PyMuPDF geometry auditor is not installed.',
                'installation':'See THIRD_PARTY_NOTICES.md and requirements_pdf_audit.lock.'}
    return _audit_pdf(path, *args, **kwargs)

def exit_code(report, strict=False):
    # Export can complete without the optional auditor. Its report remains
    # UNAVAILABLE; this is not a successful geometry check.
    if report.get('verdict')=='UNAVAILABLE':
        return 0
    return _exit_code(report,strict=strict)
