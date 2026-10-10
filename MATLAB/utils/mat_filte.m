clc
clear

% Path
Path = 'X:/sambashare/Measure/Data/FXN/20230703/C8';
RoiPath = strcat(Path, '/seg_roi');
SavePath = strcat(Path, '/seg_filt');
% path_parts = strsplit(Path, '/');
% date = path_parts{end};
date = '20230703';

list = dir([RoiPath, '/*.mat']);

for i=1:length(list)
    file_path = fullfile(list(i).folder, list(i).name);
    load(file_path);

    % SS = bwlabeln(Data_Seg);
    % stats_index_fill = regionprops(SS, 'PixelIdxLis');

    Data_Fill = fill_hole(Data_Seg_ROI);
    FF = bwlabeln(Data_Fill);
    stats_index_fill = regionprops(FF, 'PixelIdxLis');

    Data_Fill_Filt = zeros(512,800,800);
    for j = 1:length(stats_index_fill)
        Index_Temp = stats_index_fill(j).PixelIdxList;
        Volume_Temp = length(Index_Temp);
        if Volume_Temp > 10 % 过滤体积小于 10 的类器官
            for k = 1:length(Index_Temp)
                Data_Fill_Filt(Index_Temp(k)) = Data_Fill(Index_Temp(k));
            end
        end
    end

    FF2 = bwlabeln(Data_Fill_Filt);
    stats_index_fill2 = regionprops(FF2, 'PixelIdxLis');
    name = list(i).name;
    name = name(1:end-4);
    save(fullfile(SavePath, strcat(name, '_', date, '.mat')),'Data_Fill_Filt')
    fprintf('[%d/%d] %s Complete!\n',i, length(list), file_path)
end