% imread("X:\sambashare\SAM2-UNet-M\Data_test\test\masks\segmentation-29-101.png");
Test = zeros(512,800,800);
Data_Seg = Data_Seg_ROI;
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

Data_Fill = bwlabeln(Data_Fill);
stats = regionprops(Data_Fill, 'Area');
stats = struct2cell(stats);
% 类器官数目
Num_Analysis = length(stats);
stats_area_fill = cell2mat(stats(1,:));

Data_Cavity = xor(logical(Data_Seg), Data_Fill ); % 空腔为 1，其余为 0

Data_Cavity_lb = bwlabeln(Data_Cavity);
stats = regionprops(Data_Cavity_lb,'Area','PixelIdxList');
stats = struct2cell(stats);

stats_cavity_area = cell2mat(stats(1,:));
sort_cavity_area = sort(stats_cavity_area,'descend');
for i = 4:4
    temp_area = sort_cavity_area(i);
    temp_index = find(stats_cavity_area==temp_area);
    stats_cavity_pixel = stats{2,temp_index};
    for j=1:length(stats_cavity_pixel)  
        Test(stats_cavity_pixel(j)) = Data_Cavity(stats_cavity_pixel(j));
    end
end
