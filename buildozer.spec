[app]
title = ActuatorLab 3D
package.name = actuatorlab
package.domain = org.actuatorlab
source.dir = .
source.include_exts = py,kv,png,jpg,csv,json
source.exclude_dirs = .venv, tests, tools, __pycache__, bin
source.exclude_patterns = test_*.py
version = 0.1.0
requirements = python3,kivy,pyjnius
orientation = portrait
fullscreen = 0
android.archs = x86_64
android.minapi = 28
android.allow_backup = False
android.accept_sdk_license = False

[buildozer]
log_level = 2
warn_on_root = 1
