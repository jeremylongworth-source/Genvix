# Third-party notices | Windows PNG preview

Scope: GenVix project files and separately fetched dependencies. The package-level license references below do not resolve all native or vendored components in dependency wheels. Keep dependency licenses and required notices with any dependency redistribution.

The MIT license applies only to first-party GenVix project files. It does not relicense dependencies, third-party code or assets, native libraries, external executables, or codecs. No dependency is covered merely because GenVix imports or invokes it.

## Distribution boundary

The GenVix source archive includes the original box quickstart scene; the wheel does not. GenVix's source, sdist, and wheel do not include dependency wheels or third-party native binaries. Runtime dependencies are obtained separately from PyPI and remain subject to their own licenses and notices. This document summarizes selected package-level license information; it is not a complete native SBOM and does not claim that all upstream attribution questions are resolved.

## Direct dependencies and related build/transitive components

GenVix declares six direct runtime requirements in pyproject.toml. jsonschema remains a range, so its resolved version depends on the selected compatible release. The llvmlite and setuptools rows identify an observed transitive dependency and the build tool, respectively. These eight rows are a selected package-level summary, not a complete transitive/native SBOM.

| Component | Requirement or role | Observed version | Primary upstream label | Source |
|---|---|---|---|---|
| jsonschema | >=4.26,<5 | 4.26.0 | MIT | [Official upstream license](https://raw.githubusercontent.com/python-jsonschema/jsonschema/v4.26.0/COPYING) |
| NumPy | ==2.3.5 | 2.3.5 | BSD-3-Clause | [Official upstream license](https://raw.githubusercontent.com/numpy/numpy/v2.3.5/LICENSE.txt) |
| VTK | ==9.6.2 | 9.6.2 | BSD-3-Clause | [Official upstream license](https://raw.githubusercontent.com/Kitware/VTK/v9.6.2/Copyright.txt) |
| SciPy | ==1.17.0 | 1.17.0 | BSD-3-Clause | [Official upstream license](https://raw.githubusercontent.com/scipy/scipy/v1.17.0/LICENSE.txt) |
| Pillow | ==13.0.0 | 13.0.0 | MIT-CMU | [Official upstream license](https://raw.githubusercontent.com/python-pillow/Pillow/13.0.0/LICENSE) |
| Numba | ==0.65.1 | 0.65.1 | BSD-2-Clause | [Official upstream license](https://raw.githubusercontent.com/numba/numba/0.65.1/LICENSE) |
| llvmlite | Numba transitive <0.48,>=0.47.0dev0 | 0.47.0 | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception (observed metadata) | [Official upstream license](https://raw.githubusercontent.com/numba/llvmlite/v0.47.0/LICENSE); [LLVM-related terms](https://raw.githubusercontent.com/numba/llvmlite/v0.47.0/LICENSE.thirdparty) |
| setuptools | >=82,<83 (build only) | 82.0.1 | MIT | [Official upstream license](https://raw.githubusercontent.com/pypa/setuptools/v82.0.1/LICENSE) |

Labels summarize the main upstream license for the observed version linked in the table only; they are not a license assertion for every future version allowed by a requirement range. They do not replace the upstream text or the full notices shipped with the exact dependency artifact. In particular, NumPy, SciPy, Pillow, Numba and llvmlite carry additional native/vendored or third-party terms in the observed distributions. llvmlite's observed metadata includes Apache-2.0 with the LLVM exception as well as BSD-2-Clause; it is not simply MIT.

Known separately installed dependency relationships include VTK → matplotlib, Numba → llvmlite/NumPy, SciPy → NumPy, and jsonschema → attrs/jsonschema-specifications/referencing/rpds-py. Exact final versions, platform-wheel hashes, bundled native components and complete attribution remain for the release SBOM and review.

## External FFmpeg and ffprobe

FFmpeg and ffprobe are external, are not included, and are not required for the Windows PNG quickstart. Video export is outside this preview's qualification.

## Retention and completion

Keep the exact upstream copyright and license texts with any dependency artifact that is actually redistributed, according to its applicable terms. Linking here does not substitute for required notices accompanying a redistribution. A future dependency-bundling decision requires a separate reviewed inventory.

The first-party project lineage is recorded separately from dependency attribution. No third-party media or gallery assets are identified in the reviewed source inventory. Any future examples or rendered outputs need their own exact input/output and rights review.


