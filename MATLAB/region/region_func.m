% 输出选项1：'Data_Seg_ROI' (裁切后的三维数据)
% 输出选项2: 'proj_xy,proj_yz' (裁切后的投影图)
% 输出选项3：'x_start,x_end,y_start,y_end,z_start,z_end' (裁切坐标)

function [proj_xy,proj_yz] = region_func(Data_Seg)
% X 轴方向
proj_xy = sum(Data_Seg,3);
res_x = sum(proj_xy,2);
test = find(res_x ==0);
temp = find(test<=100);
if isempty(temp)
    x_start = 1;
else
    idx = temp(end);
    x_start = test(idx);
end
test = find(res_x == 0);
temp = find(test>=200);
idx = temp(1);
x_end = test(idx);
% 更新 Data_Seg
Data_Seg_ROI = zeros(512, 800, 800);
Data_Seg_ROI(x_start:x_end, :, :) = Data_Seg(x_start:x_end, :, :);

% Y 轴方向
proj_xy = sum(Data_Seg_ROI,3); 
res_y = sum(proj_xy,1);
test = find(res_y == 0);
temp1 = find(test<=200);
if isempty(temp1)
    y_start = 1;
else
    idx1 = temp1(end);
    y_start = test(idx1);
end
temp2 = find(test>=600);
if isempty(temp2)
    y_end = 800;
else
    idx2 = temp2(1);
    y_end = test(idx2);
end
% 更新 Data_Seg
Data_Seg_ROI = zeros(512, 800, 800);
Data_Seg_ROI(x_start:x_end, y_start:y_end, :) = Data_Seg(x_start:x_end, y_start:y_end, :);

% Z 轴方向
proj_yz = squeeze(sum(Data_Seg_ROI,1));
res_z = sum(proj_yz,1);

test = find(res_z == 0);
temp1 = find(test<=200);
if isempty(temp1)
    z_start = 1;
else
    idx1 = temp1(end);
    z_start = test(idx1);
end
temp2 = find(test>=600);
if isempty(temp2)
    z_end = 800;
else
    idx2 = temp2(1);
    z_end = test(idx2);
end
% 更新 Data_Seg
Data_Seg_ROI = zeros(512, 800, 800);
Data_Seg_ROI(x_start:x_end, y_start:y_end, z_start:z_end) = Data_Seg(x_start:x_end, y_start:y_end, z_start:z_end);

% 展示投影
proj_xy = sum(Data_Seg_ROI,3); 
proj_yz = squeeze(sum(Data_Seg_ROI,1));
end
