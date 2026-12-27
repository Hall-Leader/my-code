"""sitecustomize —— 修复本环境下 tempfile.mkdtemp() 产生的目录不可写的问题。

问题实测（2026-10-14，eac-beta 沙箱 / Python 3.14.3）：
    os.mkdir(p, 0o700)  -> 随后写 p/x.txt 报 PermissionError [Errno 13]
    os.mkdir(p)         -> 正常
    tempfile.mkdtemp()  -> 内部即 os.mkdir(file, 0o700)  -> 目录不可写

后果：pip 解包、venv/ensurepip、PyInstaller 的工作目录全部失败在写临时文件这一步。

修法：用不传 mode 的方式重建 tempfile.mkdtemp（并在 PermissionError 时跳过该候选名）。
注入方式：把本目录放进 PYTHONPATH，Python 启动时 site 模块会自动导入 sitecustomize。
关闭方式：设环境变量 DSH_MKDTEMP_FIX=0。
"""

import os
import tempfile

if os.environ.get("DSH_MKDTEMP_FIX", "1") != "0" and not getattr(tempfile, "_dsh_mkdtemp_patched", False):
    _TMP_MAX = getattr(tempfile, "TMP_MAX", 10000)
    _sanitize = getattr(tempfile, "_sanitize_params", None)
    _names = getattr(tempfile, "_get_candidate_names", None)

    if _sanitize is not None and _names is not None:

        def _mkdtemp(suffix=None, prefix=None, dir=None):
            prefix, suffix, dir, _output_type = _sanitize(prefix, suffix, dir)
            names = _names()
            last_error = None
            for _ in range(_TMP_MAX):
                name = next(names)
                path = os.path.join(dir, prefix + name + suffix)
                try:
                    os.mkdir(path)  # 关键：不传 0o700
                except FileExistsError:
                    continue
                except PermissionError as exc:  # 该候选名落在不可写的父目录下
                    last_error = exc
                    continue
                except OSError as exc:  # 父目录不存在/磁盘满等
                    last_error = exc
                    continue
                return path
            raise FileExistsError(
                f"no usable temporary directory name found in {dir!r}"
                + (f" (last error: {last_error})" if last_error else "")
            )

        tempfile.mkdtemp = _mkdtemp
        tempfile._dsh_mkdtemp_patched = True

        # TemporaryDirectory 内部引用的是模块级 mkdtemp，patch 后自动生效；
        # 但清理时的 rmtree 在本环境会因 "Everyone: Deny DeleteSubdirectoriesAndFiles"
        # 而报错，这里把默认行为改成忽略清理错误，避免刷屏。
        _TemporaryDirectory = getattr(tempfile, "TemporaryDirectory", None)
        if _TemporaryDirectory is not None and not getattr(_TemporaryDirectory, "_dsh_patched", False):
            _orig_init = _TemporaryDirectory.__init__

            def _init(self, suffix=None, prefix=None, dir=None, ignore_cleanup_errors=True, **kwargs):
                _orig_init(
                    self,
                    suffix=suffix,
                    prefix=prefix,
                    dir=dir,
                    ignore_cleanup_errors=ignore_cleanup_errors,
                    **kwargs,
                )

            _TemporaryDirectory.__init__ = _init
            _TemporaryDirectory._dsh_patched = True
