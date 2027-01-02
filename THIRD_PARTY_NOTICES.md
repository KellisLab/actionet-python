# Third-party notices

actionet is released under the MIT License (`LICENSE`). Its compiled extension includes the C++
library libactionet (`src/libactionet`, MIT License, `src/libactionet/LICENSE`) and the
third-party code below. `src/libactionet/THIRD_PARTY_NOTICES.md` describes libactionet's
components in more detail.

| Component | Version | License | License text | Upstream |
|---|---|---|---|---|
| Armadillo | 15.8.1 | Apache-2.0 | `src/libactionet/include/extern/armadillo/LICENSE.txt`, with its notice `src/libactionet/include/extern/armadillo/NOTICE.txt` | <https://arma.sourceforge.net> |
| hnswlib | 0.9.0, patched | Apache-2.0 | `src/libactionet/include/extern/hnswlib/LICENSE` | <https://github.com/nmslib/hnswlib> |
| aarand | 1.1.0 | MIT | `src/libactionet/include/extern/aarand/LICENSE` | <https://github.com/LTLA/aarand> |
| colorspace | 2010, reformatted | BSD-2-Clause | reproduced in `src/libactionet/THIRD_PARTY_NOTICES.md` | <https://getreuer.info/posts/colorspace/> |
| fastapprox | 259f553, the `fasterlog2` formula only | BSD-3-Clause | `src/libactionet/vendor/notices/fastapprox.txt` | <https://github.com/pmineiro/fastapprox> |
| pybind11 | the version the build installs (`pybind11>=2.13.0,<4`) | BSD-3-Clause | reproduced below | <https://github.com/pybind/pybind11> |

Wheels carry these license texts in their `.dist-info/licenses/` directory.

## pybind11

The Python bindings (`src/actionet/bindings`) are compiled against pybind11's headers. Its license:

```text
Copyright (c) 2016 Wenzel Jakob <wenzel.jakob@epfl.ch>, All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
