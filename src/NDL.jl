# Copyright (c) 2026 Dimitris Metaxakis, CEID-HPCLAB, University of Patras.
# Distributed under the GNU General Public License v2.0 (see COPYING).
module NDL

import Torcalia

include("utils.jl")
include("backend.jl")
include("gradient.jl")
include("jacobian.jl")
include("hessian.jl")

export AbstractBackend, SerialBackend, ThreadsBackend, TorcaliaBackend
export ndl_gradient, ndl_jacobian, ndl_hessian, ndl_hessian_from_grad, ndl_grad_hessian
export ndl_machine_eps

end # module NDL
