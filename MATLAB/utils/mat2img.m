clc
clear


% File path
Path = "X:\sambashare\Measure\GT\cluster\C7_0703_cluster.mat";
SavePath = "X:\sambashare\Measure\GT\seg_img\C7_0703";
load(Path);

% Number_Analysis = 20;
% 孔洞填充
% Data_Fill = zeros(512,800,800);
% for i = 1:800
%     img_seg = Data_Seg(:,:,i);
%     img_fill = imfill(img_seg,'holes');
%     Data_Fill(:,:,i) = img_fill;
% end
% clear img_seg img_fill i Data_Seg
% 
% 获得类器官列表
% FF = bwlabeln(Data_Fill);
% Volume = regionprops(FF,'Area');
% Volume = cell2mat(struct2cell(Volume));
% Fill_Pixel_list = regionprops(FF,'PixelIdxList');
% clear FF
% 
% 按照所需计算类器官数量，获得它们的Index
% Index = zeros(Number_Analysis,1);
% 
% 将类器官按照体积进行降序排列
% Volume_descend = sort(Volume,'descend');
% for i = 1:Number_Analysis
%     Index(i) = find(Volume == Volume_descend(i));
% end
% clear i volume Volume_descend
% 
% Data_Fill_ROI = zeros(512,800,800);
% for j = 1:length(Index)
%     Index_Temp = Fill_Pixel_list(Index(j)).PixelIdxList;
%     for i = 1:length(Index_Temp)
%         Data_Fill_ROI(Index_Temp(i)) = Data_Fill(Index_Temp(i));
%     end
% end

for i=1:800
    slice = Data_Fill_ROI(:,:,i);
    slice = imbinarize(slice, 0.5);
    % slice = slice * 255;
    slice = imrotate(slice,180);
    imwrite(slice, fullfile(SavePath, sprintf('slice_%03d.png',i)))
end