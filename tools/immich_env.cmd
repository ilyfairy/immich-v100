@echo off
rem Environment for running Immich ML's own code (reference answers): IV100_IMMICH_ML = an Immich ML installation
rem with machine-learning\.venv and cache\ (the model cache). Sets IMMICH_PY. compat\, if the installation has one
rem (modules a native Windows setup puts in front of Immich ML's own), goes on PYTHONPATH.
if not defined IV100_IMMICH_ML (echo immich_env.cmd: set IV100_IMMICH_ML to the Immich ML installation & exit /b 1)
set "IMMICH_PY=%IV100_IMMICH_ML%\machine-learning\.venv\Scripts\python.exe"
set "IMMICH_ML_WINDOWS_COMPAT=1"
set "PYTHONPATH=%IV100_IMMICH_ML%\compat"
set "MACHINE_LEARNING_CACHE_FOLDER=%IV100_IMMICH_ML%\cache"
exit /b 0
