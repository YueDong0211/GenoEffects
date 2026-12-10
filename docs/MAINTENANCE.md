# Clean a cache or uninstall GenoEffects on Linux

The [maintenance kit](https://github.com/YueDong0211/GenoEffects/releases/tag/maintenance-v0.1.0-1) works with the released 0.1.0 Linux offline installer and the Python source edition. Extract the kit into a directory outside the installation. Open a shell in that directory. Run the following with your ordinary account; leave off `--apply` to see which files qualify.

| What you want to remove | Command |
| --- | --- |
| Recognised converted-genotype caches and interrupted runs | `python3 genoeffects-maintain.py clean --apply` |
| GenoEffects from its virtual environment | `python3 genoeffects-maintain.py uninstall --apply` |
| An entire, unmodified environment created exclusively for GenoEffects by the official offline installer | `python3.12 genoeffects-maintain.py uninstall --dedicated-kit /path/to/GenoEffects-0.1.0-linux-x86_64-musl-cp312.zip --apply` |

The default installation is `$HOME/.local/share/genoeffects-0.1.0`. Set `--prefix /path/to/venv` if you installed elsewhere. The default cache and run state are under `$HOME/.genoeffects`. Supply the original `--state-dir` for a different state directory. A custom R library, output directory or study folder may live elsewhere.

**Cache cleanup.** The helper checks each run directory's name and owner and each converted store's metadata before deletion. It leaves unidentified files in place. Finish running analyses first. Current source installations use a shared state-directory lock during analysis; the companion also recognises owner records from the original native release. A separate cache passed explicitly to a project workflow stays with that project.

**Uninstalling the package.** The default operation reads the installed wheel's RECORD, checks content digests and removes the package and its two launchers. It preserves the virtual environment, unrelated Python packages, R libraries and independent studies. A changed package file is identified before any removal. The standalone command also works with the original offline venv, which can run without a local installation of pip.

**Removing a dedicated environment.** Use the system CPython 3.12 that created the environment. Keep the official ZIP outside that environment. The helper verifies the ZIP's SHA-256, compares installed package files with the original wheels and checks the virtual-environment skeleton. An unexpected file, modified application file, mounted directory, unexpected symlink or running analysis stops removal. To keep other files in a shared environment, choose the default uninstall command above. If you have lost the ZIP, [download the published kit](https://github.com/YueDong0211/GenoEffects/releases/download/v0.1.0/GenoEffects-0.1.0-linux-x86_64-musl-cp312.zip).

**Verify the outcome.** Each applied operation prints the observed change in free bytes once per filesystem. A second run with the same arguments reports the remaining candidates. Other processes and filesystem allocation can affect the observed free-space change. In the source checkout the standalone helper is [maintenance.py](../src/oryvia_science/maintenance.py). The updated source CLI also accepts `genoeffects clean` for preview and `genoeffects clean --yes` for removal.
