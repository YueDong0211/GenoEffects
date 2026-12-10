import importlib, os, sys
from pathlib import Path

def main():
    if not sys.flags.isolated or len(sys.argv)<2:
        raise SystemExit('Use the installed GenoEffects command in isolated mode.')
    root=Path(__file__).resolve().parent
    target=sys.argv[1]
    allowed={'research_cli.py','hpc_pipeline.py','gwas_cli.py','quartet_jc69.py','orthogroup_cli.py',
             'examples/paired_platform_qc.py','examples/paired_projection_review.py',
             'examples/leaf-chlorophyll/leaf_chlorophyll.py'}
    if target not in allowed:
        raise SystemExit('Unknown scientific entry point.')
    binary=(root/target).with_suffix('.so')
    sys.path.insert(0,str(root))
    from platform_runtime import clean_environment
    env=clean_environment(root)
    os.environ.clear()
    os.environ.update(env)
    os.environ['ORYVIA_ISOLATED_ENTRY']='1'
    if binary.parent != root:sys.path.insert(0,str(binary.parent))
    sys.argv=[str(binary),*sys.argv[2:]]
    return importlib.import_module(binary.stem)._native_entry()
