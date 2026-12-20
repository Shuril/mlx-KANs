import sys

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext


class ObjCBuildExt(build_ext):
    """Custom build_ext supporting .m Objective-C sources on macOS."""

    def build_extensions(self):
        if sys.platform == "darwin":
            # Allow .m files to be compiled by clang as Objective-C
            if ".m" not in self.compiler.src_extensions:
                self.compiler.src_extensions.append(".m")
            orig_compile = self.compiler._compile

            def _compile(obj, src, ext, cc_args, extra_postargs, pp_opts):
                post = list(extra_postargs or [])
                if src.endswith(".m"):
                    post = [a for a in post if not a.startswith("-std=")]
                    post += ["-fobjc-arc"]
                return orig_compile(obj, src, ext, cc_args, post, pp_opts)

            self.compiler._compile = _compile
        super().build_extensions()


if sys.platform == "win32":
    extra_compile_args = [
        "/O2",
        "/std:c11",
        "/W4",
    ]
else:
    extra_compile_args = [
        "-O3",
        "-ffp-contract=fast",
        "-fno-math-errno",
        "-fno-trapping-math",
        "-Wall",
        "-Wextra",
        "-Wno-unused-function",
        "-std=c11",
    ]
extra_link_args = []
sources = [
    "csrc/kan_math.c",
    "csrc/amx_backend.c",
    "csrc/py_bindings.c",
]

if sys.platform == "darwin":
    sources.append("csrc/metal_runtime.m")
    define_macros = [("MLX_KANS_HAS_METAL", "1")]
    extra_link_args += [
        "-framework", "Metal",
        "-framework", "Foundation",
        "-framework", "Accelerate",
    ]
else:
    define_macros = [("MLX_KANS_HAS_METAL", "0")]
    if sys.platform != "win32":
        extra_link_args.append("-lm")

ext_modules = [
    Extension(
        name="mlx_kans._mlx_kans_c",
        sources=sources,
        include_dirs=["include", "csrc"],
        define_macros=define_macros,
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    )
]

setup(
    name="mlx-KANs",
    version="0.2.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    package_data={"mlx_kans": ["metal/*.metal", "py.typed"]},
    include_package_data=True,
    ext_modules=ext_modules,
    cmdclass={"build_ext": ObjCBuildExt},
)
