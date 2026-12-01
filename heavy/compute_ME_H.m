% Computes the local equilibrium along the second dimension of a
% multi-dimensional array.
%
%
% dI:     Magnitude of the derivative of an image (multi-dimensional array)
%         along its second dimension, raised to a power. For instance, for
%         an image 'I', 'dI' could be diff(I,1,dim).^2 (see usage in univSeg_H.m).
%
% alpha:  Weighting of the edges.
% dim:    The dimension through which the CMs are computed (default: 1).
%
% CM:     Local CMs computed along the second dimension of 'dI'.
% dist:   The distance from each voxel to its computed local CM.
%
% See also:  run.m and univSeg.m


function [meanEstimate, distance] = computeME_H(gradSignal, scaleFactor, axisDim)

% Default dimension
if nargin < 3
    axisDim = 1;
end

% --- Coordinate grid along chosen dimension ---
gridShape = ones(1, ndims(gradSignal));
gridShape(axisDim) = size(gradSignal, axisDim);

coords = reshape(1:size(gradSignal, axisDim), gridShape);

% Support GPU arrays
if isa(gradSignal, 'gpuArray')
    coords = gpuArray(coords);
end

% --- Center coordinates ---
centerVal = mean(coords);
centeredCoords = coords - centerVal;

% --- Integrated signal ---
accumulated = scaleFactor * cumsum(gradSignal, axisDim);
clear gradSignal

% --- Zero-mean normalization ---
accumulated = accumulated - mean(accumulated, axisDim);

% --- Exponential transforms ---
expPos = exp(accumulated);
expNeg = exp(-accumulated);
clear accumulated

% --- Forward and reverse weighted sums ---
forwardNum  = cumsum(centeredCoords .* expPos, axisDim);
reverseNum  = cumsum(centeredCoords .* expNeg, axisDim, 'reverse');

forwardDen  = cumsum(expPos, axisDim);
reverseDen  = cumsum(expNeg, axisDim, 'reverse');

% --- Final mean estimate ---
numerator   = expNeg .* forwardNum + expPos .* reverseNum;
denominator = expNeg .* forwardDen + expPos .* reverseDen;

meanEstimate = numerator ./ denominator + centerVal;

% Handle numerical instability
meanEstimate(isinf(meanEstimate)) = nan;

% --- Optional distance output ---
if nargout > 1
    distance = abs(meanEstimate - coords);
end

end
