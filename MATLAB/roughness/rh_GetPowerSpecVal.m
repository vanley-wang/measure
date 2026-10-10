function [ps_val] = rh_GetPowerSpecVal(img_mat)
    fft3mat = fftshift(fftn(double(img_mat)));
    % 计算功率谱
    ps_val = abs(fft3mat).^2;
end