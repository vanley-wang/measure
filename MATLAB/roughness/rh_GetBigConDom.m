%函数1、求最大连通图
function [output_image,area] = rh_GetBigConDom(img)
    %本函数求二值化的图像的最大连通域
    input_image = imfill(img,'hole');%填充连通域内孤立的孔洞
    %获取连通域信息
    [L,num] = bwlabel(input_image,4);
    x = zeros(1,num);
    for i = 1:num
        x(i) = sum(sum(L == i));
    end
    %定位最大单连通域的位置
    [~,n] = max(x);
    %输出图像
    output_image = (L == n);
    %输出最大单连通域的面积
    area = sum(sum(output_image));
end