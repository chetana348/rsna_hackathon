
%% Read the input TIFF image
I = double(imread('ct_liver.tif'));

% Normalize image intensity between 0 and 1
I = I - min(I(:));
I = I / max(I(:));

%% Run the segmentation
clear param

param.alpha = 100;
param.randIterNum = 700;
param.maxIter = 500;
param.showFigure = true;

% Run segmentation
L = uniSeg_H(I, param);

%% Visualize the results
figure

% Original image
subplot(1,2,1)
imagesc(I)
axis equal tight
title('Original Image')
colormap(gca, gray)

% Segmentation labels
subplot(1,2,2)
edgeL = L;
edgeL([diff(L,1,1); zeros(1,size(L,2))] | ...
    [diff(L,1,2) zeros(size(L,1),1)]) = 0;

imagesc(edgeL)
axis equal tight
title('Segmentation Labels')

% Random colormap for different regions
cMap = hsv(max(L(:)));
colormap(gca, [0 0 0; cMap(randperm(size(cMap,1)),:)]);
