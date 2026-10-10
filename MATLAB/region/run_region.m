%% 输出裁切后的三维数据 Data_Seg
path = "X:\sambashare\SAM2-UNet\ICC005\20230703\seg";
save_path = "X:\sambashare\SAM2-UNet\ICC005\20230703\seg_roi";
list = dir(strcat(path, "/*.mat"));

for n=1:length(list)
    temp_path = fullfile(path, list(n).name);
    load(temp_path);
    
    % 在 region_func 中可以选择输出内容
    [Data_Seg_ROI] = region_func(Data_Seg);
    
    % 保存为 Data_Seg.mat
    name = strcat(list(n).name(1:end-4), '.mat');
    save_name = fullfile(save_path, name);
    save(save_name, 'Data_Seg_ROI')

    fprintf('[%d/%d] %s Complete!\n',n, length(list), list(n).name)
end


%% 输出裁切后的投影图 proj_xy,proj_yz
path = "X:\sambashare\SAM2-UNet\ICC005\20230703\seg";
save_path = "X:\sambashare\SAM2-UNet\ICC005\20230703\seg_roi";

list = dir(strcat(path, "/*.mat"));

for n=1:length(list)
    temp_path = fullfile(path, list(n).name);
    load(temp_path);
    
    % 在 region_func 中可以选择输出内容
    [proj_xy,proj_yz] = region_func(Data_Seg);
    
    % 保存为 .png 图片
    name1 = strcat(list(n).name(1:end-4), '_1.png');
    name2 = strcat(list(n).name(1:end-4), '_2.png');
    save_name1 = fullfile(save_path, name1);
    save_name2 = fullfile(save_path, name2);
    imwrite(proj_xy,save_name1)
    imwrite(proj_yz,save_name2)

    fprintf('[%d/%d] %s Complete!\n',n, length(list), list(n).name)
end


%% 输出裁切坐标 x_start, x_end, y_start, y_end, z_start, z_end
path = 'X:/sambashare/Measure/Data/FXN/20230701/seg';
save_path = 'X:/sambashare/Measure/Data/FXN/20230701/seg_roi';
excel_name = fullfile(save_path, 'FXN-0701.xlsx');

list = dir([path, '/*.mat']);

% 初始化保存变量
Index = strings(length(list),1);
x_start_ls = zeros(length(list),1);
x_end_ls = zeros(length(list),1);
y_start_ls = zeros(length(list),1);
y_end_ls = zeros(length(list),1);
z_start_ls = zeros(length(list),1);
z_end_ls = zeros(length(list),1);

for n=1:length(list)
    temp_path = fullfile(path, list(n).name);
    load(temp_path);
    
    % 在 region_func 中可以选择输出内容
    [x_start,x_end,y_start,y_end,z_start,z_end] = region_func(Data_Seg);
    
    % 保存变量
    Index(n) = string(list(n).name);
    x_start_ls(n) = x_start;
    x_end_ls(n) = x_end;
    y_start_ls(n) = y_start;
    y_end_ls(n) = y_end;
    z_start_ls(n) = z_start;
    z_end_ls(n) = z_end;

    fprintf('[%d/%d] %s Complete!\n',n, length(list), list(n).name)

% 保存为 Excel 表格
T = table(Index, x_start_ls, x_end_ls, y_start_ls, y_end_ls, z_start_ls, z_end_ls);
writetable(T,excel_name,'Sheet',1,'Range','A1','WriteVariableNames',true);
end