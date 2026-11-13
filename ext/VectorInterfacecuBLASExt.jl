module VectorInterfacecuBLASExt

using VectorInterface, cuBLAS, LinearAlgebra
using cuBLAS.CUDACore: CuVector, StridedCuVector, DenseCuArray, GPUArrays

const cuBLASVector{T <: LinearAlgebra.BlasFloat} = Union{DenseCuArray{T}, StridedCuVector{T}}

function VectorInterface.inner(x::cuBLASVector{T}, y::cuBLASVector{T}) where {T <: Real}
    n = length(x)
    n == length(y) || throw(DimensionMismatch("dot product arguments have lengths $(length(x)) and $(length(y))"))
    result = Scalar(similar(x, 1))
    cuBLAS.dot(n, x, y, result)
    return result
end

function VectorInterface.inner(x::cuBLASVector{T}, y::cuBLASVector{T}) where {T <: Complex}
    n = length(x)
    n == length(y) || throw(DimensionMismatch("dot product arguments have lengths $(length(x)) and $(length(y))"))
    result = Scalar(similar(x, 1))
    cuBLAS.dotc(n, x, y, result)
    return result
end

function VectorInterface.innernorm(x::cuBLASVector)
    n = length(x)
    result = Scalar(similar(x, real(eltype(x)), 1))
    cuBLAS.nrm2(length(x), x, result)
    return result
end

end
