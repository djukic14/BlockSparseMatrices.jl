"""
    abstract type AbstractBlockMatrix{T} <: LinearMap{T}

Abstract type representing a block matrix with element type `T`.
The block matrix is composed of a small number of smaller matrix blocks, allowing for
efficient storage and computation.

# Notes

  - The `AbstractBlockMatrix` type serves as a base for concrete block matrix implementations,
    providing a common interface for linear algebra operations.
"""
abstract type AbstractBlockMatrix{T} <: LinearMap{T} end

function Base.eltype(m::AbstractBlockMatrix{T}) where {T}
    return eltype(typeof(m))
end

function Base.eltype(::Type{<:AbstractBlockMatrix{T}}) where {T}
    return T
end

function Base.size(A::AbstractBlockMatrix)
    return A.size
end

function LinearMaps._unsafe_mul!(
    y::AbstractVector, A::M, x::AbstractVector
) where {
    Z<:AbstractBlockMatrix,
    M<:Union{Z,LinearMaps.AdjointMap{<:Any,Z},LinearMaps.TransposeMap{<:Any,Z}},
}
    return LinearMaps._unsafe_mul!(y, A, x, true, false)
end

"""
    scheduler(A::AbstractBlockMatrix)

Returns the scheduler associated with the given `AbstractBlockMatrix` instance.
This scheduler is responsible for managing the parallel computation of matrix-vector products.

# Returns

  - The scheduler associated with the matrix.

# Notes

  - The scheduler is used to coordinate the computation of matrix-vector product.
"""
function scheduler(A::AbstractBlockMatrix)
    return A.scheduler
end

function scheduler(
    A::M
) where {
    Z<:AbstractBlockMatrix,
    T,
    M<:Union{LinearMaps.AdjointMap{T,Z},LinearMaps.TransposeMap{T,Z}},
}
    return scheduler(A.lmap)
end

# return the number of nonzeros in a block
function _nnz(A)
    return SparseArrays.nnz(A)
end

function _nnz(A::AbstractArray)
    return prod(size(A))
end

_isintegertype(P) = P <: Integer && !(P <: Bool)

# Concrete integer type of the index sets in `indices`. It is read from the container's
# element type when that is a vector type with a concrete element type; otherwise it is
# determined from the stored values.
function _setsindextype(indices)
    S = eltype(indices)
    S <: AbstractVector && _isconcreteinteger(eltype(S)) && return eltype(S)
    P = mapreduce(promote_type, indices; init=Union{}) do i
        i isa AbstractVector || throw(
            ArgumentError(
                "Block index sets must be vectors of indices, got an element of type $(typeof(i))",
            ),
        )
        return mapreduce(_valueindextype, promote_type, i; init=Union{})
    end
    P === Union{} && return Int  # no index values at all
    _isconcreteinteger(P) ||
        throw(ArgumentError("Block index sets must contain integers, got element type $P"))
    return P
end

function _valueindextype(x)
    _isintegertype(typeof(x)) || throw(
        ArgumentError(
            "Block index sets must contain integers, got a value of type $(typeof(x))"
        ),
    )
    return typeof(x)
end

_isconcreteinteger(P) = _isintegertype(P) && isconcretetype(P)

# Whether index sets of integer type `Q` can be used in a matrix with index type `P`.
_fitsindextype(Q, P) = _isintegertype(Q) && promote_type(Q, P) == P

# Keep index sets as given (no copy) when the container's element type is a concrete
# vector type with a concrete integer element type.
# Otherwise convert to `Vector{Vector{P}}`, so the stored container is concretely typed.
function _indexsets(indices::AbstractVector)
    P = _setsindextype(indices)
    S = eltype(indices)
    isconcretetype(S) &&
        S <: AbstractVector &&
        _isconcreteinteger(eltype(S)) &&
        return indices
    return Vector{P}[collect(P, i) for i in indices]
end

# As above, for a given index type `P`: index sets whose integer type does not fit into
# `P` are converted to `P` as well.
function _indexsets(indices::AbstractVector, ::Type{P}) where {P}
    _setsindextype(indices)
    S = eltype(indices)
    _isconcreteinteger(P) ||
        throw(ArgumentError("Index type P=$P is not a concrete integer type"))
    isconcretetype(S) &&
        S <: AbstractVector &&
        _isconcreteinteger(eltype(S)) &&
        _fitsindextype(eltype(S), P) &&
        return indices
    for i in indices
        isempty(i) && continue
        lo, hi = extrema(i)
        (typemin(P) <= lo && hi <= typemax(P)) || throw(
            ArgumentError("Block index range $lo:$hi does not fit into index type P=$P")
        )
    end
    return Vector{P}[collect(P, i) for i in indices]
end

function _indexsets(indices, args...)
    return throw(
        ArgumentError(
            "Block index sets must be given as an AbstractVector, got $(typeof(indices))"
        ),
    )
end

# The index type `P` chosen by the convenience constructors: the promotion of the integer
# element types of all index containers.
function _indextype(containers...)
    return mapreduce(promote_type, containers) do indices
        P = eltype(eltype(indices))
        _isintegertype(P) || throw(
            ArgumentError("Block index sets must contain integers, got element type $P")
        )
        return P
    end
end

# Every index container's integer type must promote to `P`.
function _checkindextype(::Type{P}, containers...) where {P}
    Q = _indextype(containers...)
    (_isconcreteinteger(P) && _fitsindextype(Q, P)) ||
        throw(ArgumentError("Index type P=$P cannot hold the index sets' integer type $Q"))
    return nothing
end

function _checkcount(blocks, containers...)
    all(indices -> length(indices) == length(blocks), containers) ||
        throw(ArgumentError("Number of blocks and index lists must match"))
    return nothing
end

function _checkindices(indices, n)
    for i in indices
        isempty(i) && continue
        lo, hi = extrema(i)
        (1 <= lo && hi <= n) || throw(
            ArgumentError("Block index range $lo:$hi is out of bounds for dimension $n")
        )
    end
    return nothing
end

# The element type of a block collection: the declared one if it is concrete, otherwise
# the promotion of the blocks' element types. An empty untyped collection keeps its
# declared element type.
function _blockeltype(blocks)
    T = eltype(eltype(blocks))
    return if isconcretetype(T) || isempty(blocks)
        T
    else
        mapreduce(eltype, promote_type, blocks)
    end
end
