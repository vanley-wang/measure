clc
clear

%% 保存为.mat文件
% % 路径
% Path = 'D:/student/student07/Data/FXN/0703/Seg';
% Save_Path = "X:/sambashare/Measure/Temp/FXN/0703/data";
% List = dir([Path, '/*.nii']);
% for n =  1 : length(List)
%     % 加载.nii数据
%     info = load_nii(fullfile(Path,List(n).name));
%     Data_Seg = info.img;
%     Data_Seg = permute(Data_Seg, [2,1,3]);
%     Data_Seg = logical(Data_Seg);
% 
%     % 保存为.mat文件
%     save_name = fullfile(Save_Path, List(n).name(1:end-4));
%     save(save_name, 'Data_Seg')
%     fprintf('%s Complete!\n', save_name)
% end


%% 保存为.png图像
% 路径
Path = "X:\sambashare\DataSet\DataSet_2023\test\volume\volume-13.nii.gz";
Save_Path = "X:\sambashare\DataSet\DataSet_2023_test_13\volume-13";
% 读取.nii文件
file = gunzip(Path);
info = load_nii(file{1});
Data_Seg = info.img;
% Data_Seg = logical(Data_Seg);
% 保存为.png图像
for i = 1:size(Data_Seg,1)
    img_name = sprintf('%d.png', i);
    t = rot90(Data_Seg(:,:,i)',4);
    save_name = fullfile(Save_Path, img_name);
    imwrite(t,save_name) 
end
