function Data_Fill = fill_hole(Data_Seg)

% % 膨胀腐蚀
% se = strel('sphere',1);
% Data_Seg = imclose(Data_Seg, se);

% 空洞填充
Data_Fill = zeros(512,800,800);
for i = 1 : 800   
    slice = Data_Seg(:,:,i);                                                          
    img_fill = imfill(slice,'holes');   
    Data_Fill(:,:,i) = img_fill;          
end

end

