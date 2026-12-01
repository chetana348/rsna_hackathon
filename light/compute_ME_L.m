
% Computes the equilibrium (CM) map along a specified dimension using
% cumulative directional weights.
%
% [centerMap, offset] = computeME_L(data, scale, axis)
%
% data:       Input image or multidimensional array containing the
%             directional weights (e.g., image gradient information).
%
% scale:      Scaling factor controlling the influence of the cumulative
%             data values on the equilibrium computation. Larger values
%             increase the sensitivity of the CM estimates to variations
%             in the input data.
%
% axis:       Dimension along which the center of equilibrium is computed
%             (default: 1). The computation is performed independently
%             along each line parallel to the specified dimension.
%
% centerMap:  equilibrium coordinate map. Each element represents the
%             estimated center of equilibrium along the specified dimension,
%             calculated using exponentially weighted cumulative sums
%             in both forward and reverse directions.
%
% offset:     Optional map containing the absolute distance between the
%             estimated equilibrium coordinates and the original
%             coordinates along the specified dimension:
%
%                 offset = abs(centerMap - coords)
%
%             Returned only when a second output argument is requested.
%
% Method:
%             1. Generate coordinates along the specified dimension and
%                calculate their mean coordinate.
%             2. Compute the scaled cumulative sum of the input data.
%             3. Center the cumulative weights by subtracting their mean.
%             4. Calculate positive and negative exponential weights.
%             5. Compute the center of equilibrium using forward and reverse
%                cumulative sums.
%             6. Add the mean coordinate to obtain the final
%                equilibrium map.
%
%             Infinite equilibrium values are replaced with NaN.


function [centerMap, offset] = computeME_L(data, scale, axis)
    % Default to dimension 1 if not specified
    if ~exist('axis', 'var')
        axis = 1;
    end

    % Setup reshaping dimensions
    dimShape = ones(1, ndims(data));
    dimShape(axis) = size(data, axis);
    
    % Generate coordinate system for given axis
    coords = reshape(1:size(data, axis), dimShape);
    coordMean = mean(coords);
    centeredCoords = coords - coordMean;

    % Compute directional weight
    weightedSum = scale * cumsum(data, axis);
    clear data

    % Normalize weights
    weightedSum = weightedSum - mean(weightedSum, axis);

    % Exponentials of the weights
    expPos = exp(weightedSum);
    expNeg = exp(-weightedSum);
    clear weightedSum

    % Numerator and denominator for center of equilibrium computation
    top = expNeg .* cumsum(centeredCoords .* expPos, axis) + ...
          expPos .* cumsum(centeredCoords .* expNeg, axis, 'reverse');
      
    bottom = expNeg .* cumsum(expPos, axis) + ...
             expPos .* cumsum(expNeg, axis, 'reverse');

    % Final center of equilibrium along the specified axis
    centerMap = top ./ bottom + coordMean;
    clear expPos expNeg

    % Handle infinities
    centerMap(isinf(centerMap)) = NaN;

    % Optional output: offset from original coordinates
    if nargout > 1
        offset = abs(centerMap - coords);
    end
end
