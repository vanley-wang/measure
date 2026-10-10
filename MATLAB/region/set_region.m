%% 按照 Excel 表格中保存的坐标裁剪 Data_Seg
path = 'X:\sambashare\Measure\Data\ICC005_P6_20230628\20230703\seg';
save_path = 'X:\sambashare\Measure\Data\ICC005_P6_20230628\20230703\seg_roi';
excel_path = "X:\sambashare\Measure\Data\ICC005_P6_20230628\20230703\ICC005_0703.xlsx";
T = readtable(excel_path);
list = dir([path, '/*.mat']);

for n=1:length(list)
    if list(n).name == T.Index{n}
        name = list(n).name;
        name = name(1:end-4);
        temp_path = fullfile(path, list(n).name);
        load(temp_path);

        x_start = T.x_start_ls(n);
        x_end = T.x_end_ls(n);
        y_start = T.y_start_ls(n);
        y_end = T.y_end_ls(n);
        z_start = T.z_start_ls(n);
        z_end = T.z_end_ls(n);

        Data_Seg_ROI = zeros(512, 800, 800);
        Data_Seg_ROI(x_start:x_end, y_start:y_end, z_start:z_end) = Data_Seg(x_start:x_end, y_start:y_end, z_start:z_end); 
        save_name = fullfile(save_path, list(n).name);
        save(save_name, 'Data_Seg_ROI')
        fprintf('[%d/%d] %s Complete!\n',n, length(list), list(n).name)
    else
        break
    end
end