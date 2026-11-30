module VectorInterfaceGPUArraysExt

using VectorInterface, GPUArrays

GPUArrays.blas_scalar(::Type{T}, s::VectorInterface.Scalar{T, <:AnyGPUVector{T}}) where {T} = s

end
