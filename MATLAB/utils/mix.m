path_xy = "X:\sambashare\FXN-mix\FXN_XY\20230703\seg_roi";
path_yz = "X:\sambashare\FXN-mix\FXN_YZ\20230703\seg_roi";
save_path = "X:\sambashare\FXN-mix\mix\20230703\seg_roi";
list_xy = dir(strcat(path_xy, "/*.mat"));
list_yz = dir(strcat(path_yz, "/*.mat"));


for n=1:length(list_xy)
    if string(list_xy(n).name) == string(list_yz(n).name)
        data_xy = load(fullfile(path_xy, list_xy(n).name)).Data_Seg_ROI;
        data_yz = load(fullfile(path_yz, list_yz(n).name)).Data_Seg_ROI;
        Data_Mix = data_xy + data_yz;
        Data_Mix = logical(Data_Mix);
        % Save
        save_name = fullfile(save_path, list_xy(n).name);
        save(save_name, 'Data_Mix')
    else
        disp("数据不匹配！");
        break
    end
    fprintf('[%d/%d] %s Complete!\n',n, length(list_xy), string(list_yz(n).name))
end
