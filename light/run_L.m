% === Configuration ===
input_folder = './examples/images';        % Folder containing input .png images
output_folder = './examples/outputs';    %der to save output segmentations
ext = '*.tif';                        % Change if using .jpg, .tif, etc.
% Create output folder if it doesn't exist
if ~exist(output_folder, 'dir')
    mkdir(output_folder);
end

% Get list of files
image_files = dir(fullfile(input_folder, ext));

% === Loop over each image ===
for i = 1:length(image_files)
    file_name = image_files(i).name;
    input_path = fullfile(input_folder, file_name);
    
    % Read and normalize image
    I = im2double(imread(input_path));
    %p1  = prctile(I(:),1);
    %p99 = prctile(I(:),99);
    
    %I = (I - p1) / (p99 - p1);
    %I(I < 0) = 0;
    %I(I > 1) = 1;
    %I = im2double(imread(input_path));

    %p1  = prctile(I(:), 1);
    %p99 = prctile(I(:), 99);
    
    %I = (I - p1) / (p99 - p1);
    %I = max(min(I,1),0);
    
    %gamma = 1.2;   % >1 makes it darker
    %I = I .^ gamma;
    
    % Segment
    if size(I, 3) == 3
        I = rgb2gray(I);
    end

    seg = univSeg_L(I);

    % Convert segmentation to color
    seg_rgb = label2rgb(seg);

    % Save result
    [~, base_name, ~] = fileparts(file_name);
    output_path = fullfile(output_folder, [base_name, '.tif']);
    imwrite(seg_rgb, output_path);

    fprintf('Saved: %s\n', output_path);
end

fprintf('Done processing %d files.\n', length(image_files));