function [X, Y, imgSize] = load_dataset(folder_path)
% LOAD_DATASET 讀取指定資料夾內的人臉影像並轉為特徵矩陣與標籤
% 輸入:
%   folder_path - 影像資料夾路徑 (例如 '...\train' 或 '...\test')
% 輸出:
%   X       - [D x N] 影像向量矩陣 (double)
%   Y       - [1 x N] 標籤 (1 = man, 0 = woman)
%   imgSize - [H W] 影像原始高與寬

    img_files = dir(fullfile(folder_path, '*.png'));
    if isempty(img_files)
        error('在資料夾 %s 中找不到任何 .png 影像！', folder_path);
    end

    N = length(img_files);
    % 自動讀取第一張影像取得尺寸，避免寫死 [640 640]
    first_img = imread(fullfile(folder_path, img_files(1).name));
    imgSize = [size(first_img, 1), size(first_img, 2)];
    D = prod(imgSize);

    X = zeros(D, N);
    Y = zeros(1, N);

    for i = 1:N
        fname = img_files(i).name;
        img = imread(fullfile(folder_path, fname));
        if size(img, 3) == 3
            img = rgb2gray(img);
        end
        X(:, i) = double(img(:));

        if startsWith(fname, 'man_', 'IgnoreCase', true)
            Y(i) = 1;
        elseif startsWith(fname, 'woman_', 'IgnoreCase', true)
            Y(i) = 0;
        else
            error('無法從檔名 %s 判斷性別標籤！', fname);
        end
    end
end