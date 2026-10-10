% 数据加载
load("X:\sambashare\Measure\Data\FXN\20230703\seg_roi\F8_20241105.mat");

% 进行闭操作
se = strel('sphere', 1);
Data_Seg = imclose(Data_Seg, se);

% 孔洞填充    
Data_Fill = zeros(512,800,800);
for j=1:800   
slice = Data_Seg(:,:,j);                                                          
img_fill = imfill(slice,'holes');   
Data_Fill(:,:,j) = img_fill;          
end

stats_area_fill = cell2mat(stats(1,:));
stats_area_box = reshape(cell2mat(stats(2,:)),[6,Num_Analysis]);
stats_index_fill = stats(3,:);