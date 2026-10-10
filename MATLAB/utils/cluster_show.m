%% 批量处理
clc 
clear

% Path
Path = 'X:/sambashare/Measure/Data/GC032-P5/20241103';

ExcelPath = strcat(Path, '/temp_excel_cluster');
SegFiletPath = strcat(Path, '/temp_seg_filt');
SavePath = strcat(Path, '/temp_seg_cluster');
% Read Excel
list = dir([ExcelPath, '/*.xlsx']);

for i=1:length(list)
    file_path = fullfile(list(i).folder, list(i).name);
    cluster = readtable(file_path).Cluster;
    
    % Read image segmentation
    [~, name, ~] = fileparts(file_path);
    % name = name(1:end-9);
    SampleName = strcat(name, '.mat');
    SamplePath = fullfile(SegFiletPath, SampleName);

    Data_Fill = load(SamplePath).Data_Fill_Filt; % load -> 'Data_Fill_Filt'

    FF = bwlabeln(Data_Fill);
    stats_index_fill = regionprops(FF, 'PixelIdxLis');
    
    % c -> number of cluster
    Data_Fill_Cluster = zeros(512,800,800);
    for c = 0:4
        temp_cluster = find(cluster==c);
        for j = 1:length(temp_cluster)
            index = temp_cluster(j);
            Pixel_Temp = stats_index_fill(index).PixelIdxList;
            for k = 1:length(Pixel_Temp)
                Data_Fill_Cluster(Pixel_Temp(k)) = (c+1)*Data_Fill(Pixel_Temp(k));
            end
        end
    end
    SaveName = fullfile(SavePath, SampleName);
    save(SaveName, 'Data_Fill_Cluster')
    fprintf('[%d/%d] %s Complete!\n', i, length(list), list(i).name)
end


%% 单独处理
% clc
% clear
% file_path = "X:/sambashare/DataProcess/Data_labels.xlsx";
% cluster = readtable(file_path, Range='N:N');
% 
% % Data path
% SamplePath = 'C:/Data/20230703/B9';
% SavePath = 'C:/Data/20230703/temple';
% 
% % Read image segmentation
% Datalist = dir([SamplePath, '\*.png']);
% for k = 1 : length(Datalist)
%     slice = imread(sprintf([SamplePath, '/', '%03d.png'], k));
%     Data_Seg(:,:,k) = logical(slice);
% end
% clear SamplePath Datalist slice i
% 
% SS = bwlabeln(Data_Seg);
% stats_area_seg = regionprops(SS, 'Area');
% stats_area_seg = cell2mat(struct2cell(stats_area_seg)); 
% stats_index_seg = regionprops(SS, 'PixelIdxLis');
% index_cell_seg = struct2cell(stats_index_seg);
% 
% x_0 = find(cluster==0);
% x_1 = find(cluster==1);
% x_2 = find(cluster==2);
% x_3 = find(cluster==3);
% % x_4 = find(label==4);
% 
% for i = 0:3
%     cluster =  eval(['x_',num2str(i)]);
% 
%     Data_Seg_ROI=zeros(512,800,800);
% 
%     for j = 1:length(cluster)
%         index = cluster(j);
% 
%         Index_Temp = stats_index_seg(index).PixelIdxList;
% 
%         for k=1:length(Index_Temp)
% 
%             Data_Seg_ROI(Index_Temp(k))=Data_Seg(Index_Temp(k));
% 
%         end
% 
%     end

%         保存为png图片
%         Path = sprintf([SavePath, '/', name, '_', 'cluster_%d'], c);
%         if ~isfolder(Path)
%             mkdir(Path)
%         end
%         for h = 1:800
%             img = Data_Seg_ROI(:,:,h);
%             imwrite(img, strcat(Path, '/', num2str(h,'%3d'),'.png'))
%         end

%     disp(file_path)
% end