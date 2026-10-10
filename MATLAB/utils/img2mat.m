clc
clear

% File path
Path = 'X:/sambashare/Measure/GT/C7/20230703/3/img';
% Name = split(Path, '/');
% Name = Name{end};

Datalist = dir([Path, '/*.png']);
Data_Seg = zeros(512,800,800);
for i = 1 : length(Datalist)
    slice = imread(sprintf([Path, '/', 'slice_%03d.png'], i-1));
    slice = imbinarize(slice);
    Data_Seg(:,:,i) = slice;
end

save('X:/sambashare/Measure/GT/C7/20230703/3/C7.mat','Data_Seg')

