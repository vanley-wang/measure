% %% 批量处理
% clc 
% clear
% 
% % Path
% Path = 'X:/sambashare/Essay/Data/FXN/20230703';
% 
% ClusterPath = strcat(Path, '/seg_cluster');
% SavePath = strcat(Path, '/cluster_img');
% 
% % Read Excel
% list = dir([ClusterPath, '/*.mat']);
% 
% for i = 1:length(list)
%     file_path = fullfile(list(i).folder, list(i).name);
% 
%     Name = list(i).name(1:end-4);
%     SampleSavePath = fullfile(SavePath, Name);
%     if ~isfolder(SampleSavePath)
%         mkdir(SampleSavePath);
%     end
% 
%     Data_Fill_Cluster = load(file_path).Data_Fill_Cluster; % load -> 'Data_Fill_ROI'
% 
%     cluster_1 = zeros(512,800,800);
%     cluster_2 = zeros(512,800,800);
%     cluster_3 = zeros(512,800,800);
%     cluster_4 = zeros(512,800,800);
%     % cluster_5 = zeros(512,800,800);
% 
%     cluster_1(Data_Fill_Cluster==1) = Data_Fill_Cluster(Data_Fill_Cluster==1);
%     cluster_2(Data_Fill_Cluster==2) = Data_Fill_Cluster(Data_Fill_Cluster==2);
%     cluster_3(Data_Fill_Cluster==3) = Data_Fill_Cluster(Data_Fill_Cluster==3);
%     cluster_4(Data_Fill_Cluster==4) = Data_Fill_Cluster(Data_Fill_Cluster==4);
%     % cluster_5(Data_Seg==5) = Data_Seg(Data_Seg==5);
% 
% 
%     for n = 1:4
%         cluster =  eval(['cluster_',num2str(n)]);
%         Path = fullfile(SampleSavePath,sprintf('/cluster_%d',n));
%         if ~isfolder(Path)
%             mkdir(Path);
%         end
%         for j = 1:800
%             slice = cluster(:,:,j);
%             slice = imrotate(slice,180);
%             slice = slice*255;
%             imwrite(slice, strcat(Path, '/', num2str(j,'%3d'),'.png'))
%         end    
%     end
% 
%     fprintf('[%d/%d] %s Complete!\n', i, length(list), list(i).name)
% end

%%
clc
clear


% Data path
SamplePath = 'X:/sambashare/Measure/GT/cluster/C7_0703_cluster.mat';
SavePath = 'X:/sambashare/Measure/GT/cluster_img/C7_0703';

% % Read image segmentation
% Datalist = dir([SamplePath, '\*.png']);
% for k = 1 : length(Datalist)
%     slice = imread(sprintf([SamplePath, '/', '%03d.png'], k));
%     Data_Seg(:,:,k) = logical(slice);
% end
% clear SamplePath Datalist slice i
Data_Seg = load(SamplePath).Data_Fill_ROI;

cluster_1 = zeros(512,800,800);
cluster_2 = zeros(512,800,800);
cluster_3 = zeros(512,800,800);
cluster_4 = zeros(512,800,800);
cluster_5 = zeros(512,800,800);

cluster_1(Data_Seg==1) = Data_Seg(Data_Seg==1);
cluster_2(Data_Seg==2) = Data_Seg(Data_Seg==2);
cluster_3(Data_Seg==3) = Data_Seg(Data_Seg==3);
cluster_4(Data_Seg==4) = Data_Seg(Data_Seg==4);
cluster_5(Data_Seg==5) = Data_Seg(Data_Seg==5);


for i = 1:5
    cluster =  eval(['cluster_',num2str(i)]);
    Path = sprintf([SavePath, '/cluster_%d'], i);
    if ~isfolder(Path)
        mkdir(Path)
    end
    for j = 1:800
        slice = cluster(:,:,j);
        slice = imrotate(slice,180);
        slice = slice*255;
        imwrite(slice, strcat(Path, '/', num2str(j,'%3d'),'.png'))
    end    
    disp(Path)
end
