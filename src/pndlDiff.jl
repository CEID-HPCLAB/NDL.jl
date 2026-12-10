# Copyright (c) 2026 Dimitris Metaxakis, CEID-HPCLAB, University of Patras.
# Distributed under the GNU General Public License v2.0 (see COPYING).
module pndlDiff

import Torcalia

include("utils.jl")
include("backend.jl")
include("gradient.jl")
include("jacobian.jl")
include("hessian.jl")

export AbstractBackend, SerialBackend, ThreadsBackend, TorcaliaBackend
export pndl_gradient, pndl_jacobian, pndl_hessian, pndl_hessian_from_grad, pndl_grad_hessian
export pndl_machine_eps

end # module pndlDiff
