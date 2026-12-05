[app]
title = ZAI
package.name = zai
package.domain = com.zai.tool
source.dir = .
source.include_exts = py,png,jpg,kv,atlas,json,txt,md
source.exclude_dirs = dist,build,zai_0.1.0_all,zai_0.2.0_amd64,docs,tests,__pycache__
source.exclude_patterns = *.spec,*.deb,*.exe,*.whl,*.zai,*.so,*.pyc
version = 0.3.2
requirements = python3,kivy,numpy
orientation = portrait
fullscreen = 0
icon = assets/icon.png
presplash = assets/icon.png
android.permissions = INTERNET,WRITE_EXTERNAL_STORAGE
android.api = 33
android.minapi = 21
android.sdk = 33
android.build_tools_version = 33.0.2
android.ndk = 25c
p4a.branch = develop

[buildozer]
log_level = 2
warn_on_root = 0
