function create_noisy_data(path,folderName,extension,ratio)
addpath(genpath(path))

%se non c'è cartella la creo
if ~exist([pwd,'\',folderName,'\'],'dir')
    mkdir([pwd,'\',folderName])
end

files = dir([path,'*.',extension]);
for i=1:length(files)
    %canzone originale
    [original,original_fs]=audioread(files(i).name);
    %rumore --> attenzione, devo usare la stessa fs della canzone originale
    [babble_noise,babble_fs]=audioread('babble.mp3');
    L = size(babble_noise,1);
    t = linspace(0, L-1, L)/babble_fs;
    [babble_noise_correct_fs,~] = resample(babble_noise, t(:), original_fs); 
    %se lunghezza rumore < del file... allungo concatenando lo stesso rumore %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    while (length(babble_noise_correct_fs) < length(original))
        babble_noise_correct_fs = [babble_noise_correct_fs; babble_noise_correct_fs];
    end
    %aggiungo rumore al file
    [noisy_signal,~,~]=sigmerge(original,babble_noise_correct_fs(1:length(original)),ratio);
    %normalizzo, sennò si ha data clipping
    noisy_signal = noisy_signal ./ max(abs(noisy_signal(:)));
    %lo salvo nella directory giusta, con aggiunta del post-fisso ".noisy" prima dell'estensione
    audiowrite([pwd,'\',folderName,'\',files(i).name(1:end-4),'_noisy.',extension],noisy_signal,original_fs);
end
