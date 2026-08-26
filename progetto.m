clear; clc
tic %per vedere quanto tempo ci impiega inizializzo qui all'inizio il conteggio
addpath(genpath(pwd))
windowLength = 0.5;
stepLength = 0.1;

%indico nelle variabili il path dei miei file
trainElectronicPath = [pwd,'\electronic\train\'];
trainMetalPath = [pwd, '\metal\train\'];
trainPopPath = [pwd,'\pop\train\'];
testElectronicPath = [pwd,'\electronic\test\'];
testMetalPath = [pwd, '\metal\test\'];
testPopPath = [pwd,'\pop\test\'];
%trasformo in mono se già non lo sono --> sovrascrivendo
fprintf('conversion to mono if stereo\n');first_wait_bar = waitbar(0,''); waitbar(0.037,first_wait_bar,'electronic (train) mono conversion');
stereo_to_mono_from_path(trainElectronicPath,'mp3'); waitbar(0.074,first_wait_bar,'metal (train) mono conversion');
stereo_to_mono_from_path(trainMetalPath,'mp3'); waitbar(0.11,first_wait_bar,'pop (train) mono conversion');
stereo_to_mono_from_path(trainPopPath,'mp3'); waitbar(0.15,first_wait_bar,'electronic (test) mono conversion');
stereo_to_mono_from_path(testElectronicPath,'mp3'); waitbar(0.18,first_wait_bar,'metal (test) mono conversion');
stereo_to_mono_from_path(testMetalPath,'mp3'); waitbar(0.22,first_wait_bar,'pop (test) mono conversion');
stereo_to_mono_from_path(testPopPath,'mp3');

fprintf('extracting TRAIN features: '); waitbar(0.25,first_wait_bar,'extracting MFCCs train features');
%inizio ad estrarre gli MFCCs per il train
train_electronic_features_MFCCs = extract_from_path(trainElectronicPath,'mp3',windowLength,stepLength);
train_metal_features_MFCCs = extract_from_path(trainMetalPath,'mp3',windowLength,stepLength);
train_pop_features_MFCCs = extract_from_path(trainPopPath,'mp3',windowLength,stepLength);
%creo le lable
labelElectronicMFCCs = repmat(1,length(train_electronic_features_MFCCs),1);
labelMetalMFCCs = repmat(2,length(train_metal_features_MFCCs),1);
labelPopMFCCs = repmat(3,length(train_pop_features_MFCCs),1);
%concateno le features
all_train_MFCCs = [train_electronic_features_MFCCs train_metal_features_MFCCs train_pop_features_MFCCs];
%concateno le label
all_labels_MFCCs = [labelElectronicMFCCs; labelMetalMFCCs; labelPopMFCCs];
%(la normalizzazione c'è, ma la faccio dopo)
fprintf('MFFCs ✓ ');  waitbar(0.29,first_wait_bar,'extracting CHROMA train features');

%ora estraggo le features chroma per il train
train_electronic_features_chroma = extract_from_path_chroma(trainElectronicPath,'mp3',windowLength,stepLength);
train_metal_features_chroma = extract_from_path_chroma(trainMetalPath,'mp3',windowLength,stepLength);
train_pop_features_chroma = extract_from_path_chroma(trainPopPath,'mp3',windowLength,stepLength);
%creo le lable
labelElectronicChroma = repmat(1,length(train_electronic_features_chroma),1);
labelMetalChroma = repmat(2,length(train_metal_features_chroma),1);
labelPopChroma = repmat(3,length(train_pop_features_chroma),1);
%concateno le features
all_train_chroma = [train_electronic_features_chroma train_metal_features_chroma train_pop_features_chroma];
%concateno le label
all_labels_chroma = [labelElectronicChroma; labelMetalChroma; labelPopChroma];
fprintf('CHROMA ✓\n');  waitbar(0.33,first_wait_bar,'train features normalization');

%ora creo gli array e matrici che uniscono le features MFCCs e CHROMA per il train
all_train_both = [all_train_MFCCs; all_train_chroma];
%diciamo che le labels MFCCs e CHROMA coincidono... ne prendo uno tra i due...
all_labels_both = all_labels_MFCCs;

%faccio normalizzazione dei train
%per MFCCs
all_train_MFCCs = all_train_MFCCs';
mn_MFCCs = mean(all_train_MFCCs);
st_MFCCs = std(all_train_MFCCs);
all_train_MFCCs =  (all_train_MFCCs - repmat(mn_MFCCs,size(all_train_MFCCs,1),1))./repmat(st_MFCCs,size(all_train_MFCCs,1),1);
%per CHROMA
all_train_chroma = all_train_chroma';
mn_chroma = mean(all_train_chroma);
st_chroma = std(all_train_chroma);
all_train_chroma =  (all_train_chroma - repmat(mn_chroma,size(all_train_chroma,1),1))./repmat(st_chroma,size(all_train_chroma,1),1);
%per entrambi
all_train_both = all_train_both';
mn_both = mean(all_train_both);
st_both = std(all_train_both);
all_train_both =  (all_train_both - repmat(mn_both,size(all_train_both,1),1))./repmat(st_both,size(all_train_both,1),1);

%inizio ad estrarre gli MFCCs per il test
fprintf('extracting TEST features: ');  waitbar(0.37,first_wait_bar,'extracting MFFCs test features');
%inizio ad estrarre gli MFCCs per il test
test_electronic_features_MFCCs = extract_from_path(testElectronicPath,'mp3',windowLength,stepLength);
test_metal_features_MFCCs = extract_from_path(testMetalPath,'mp3',windowLength,stepLength);
test_pop_features_MFCCs = extract_from_path(testPopPath,'mp3',windowLength,stepLength);
%creo le label
testElectronicLabelMFCCs = repmat(1,length(test_electronic_features_MFCCs),1);
testMetalLabelMFCCs = repmat(2,length(test_metal_features_MFCCs),1);
testPopLabelMFCCs = repmat(3,length(test_pop_features_MFCCs),1);
%concateno le features
all_test_MFCCs = [test_electronic_features_MFCCs test_metal_features_MFCCs test_pop_features_MFCCs];
%concateno le labels in quello che sarà il ground truth
ground_truth_MFCCs = [testElectronicLabelMFCCs; testMetalLabelMFCCs; testPopLabelMFCCs];
fprintf('MFCCs ✓ ');  waitbar(0.41,first_wait_bar,'extracting CHROMA test features');

%ora estraggo le features chroma per il test
test_electronic_features_chroma = extract_from_path_chroma(testElectronicPath,'mp3',windowLength,stepLength);
test_metal_features_chroma = extract_from_path_chroma(testMetalPath,'mp3',windowLength,stepLength);
test_pop_features_chroma = extract_from_path_chroma(testPopPath,'mp3',windowLength,stepLength);
%creo le label
testElectronicLabelChroma = repmat(1,length(test_electronic_features_chroma),1);
testMetalLabelChroma = repmat(2,length(test_metal_features_chroma),1);
testPopLabelChroma = repmat(3,length(test_pop_features_chroma),1);
%concateno le features
all_test_chroma = [test_electronic_features_chroma test_metal_features_chroma test_pop_features_chroma];
%concateno le labels in quello che sarà il ground truth
ground_truth_chroma = [testElectronicLabelChroma; testMetalLabelChroma; testPopLabelChroma];

%ora creo gli array e matrici che uniscono le features MFCCs e CHROMA per il test
all_test_both = [all_test_MFCCs; all_test_chroma];
%anche qua, i ground truth tra MFCCs e CHROMA sono uguali, ne scelgo uno  tra i due
ground_truth_both = ground_truth_MFCCs;
fprintf('CHROMA ✓\n\n');  waitbar(0.44,first_wait_bar,'test features normalization');

%faccio normalizzazione dei test
%per MFCCs
all_test_MFCCs = all_test_MFCCs';
all_test_MFCCs =  (all_test_MFCCs - repmat(mn_MFCCs,size(all_test_MFCCs,1),1))./repmat(st_MFCCs,size(all_test_MFCCs,1),1);
%per CHROMA
all_test_chroma = all_test_chroma';
all_test_chroma =  (all_test_chroma - repmat(mn_chroma,size(all_test_chroma,1),1))./repmat(st_chroma,size(all_test_chroma,1),1);
%per entrambi
all_test_both = all_test_both';
all_test_both =  (all_test_both - repmat(mn_both,size(all_test_both,1),1))./repmat(st_both,size(all_test_both,1),1);

%ora faccio train kNN
%prima usando gli MFCCs
fprintf('MFCCs kNN\n'); waitbar(0.48,first_wait_bar,'kNN training with MFFCs features');
k=[1 5 10 20];
MFCCsRate = zeros(length(k),3);
for kk=1:length(k)
    fprintf(['kNN... with number of neighbours: ',mat2str(k(kk)), ' recognition rate: '])
    Mdl = fitcknn(all_train_MFCCs,all_labels_MFCCs','NumNeighbors',k(kk));
    %test del kNN
    kNN_predicted_label = predict(Mdl,all_test_MFCCs);
    %misura della performance
    correct = 0;
    for i=1:length(kNN_predicted_label)
        if kNN_predicted_label(i)==ground_truth_MFCCs(i)
            correct=correct+1;            
        end
    end
    MFCCsRate(kk,1) = (correct/length(kNN_predicted_label))*100;
    MFCCsRate(kk,2) = 1;
    MFCCsRate(kk,3) = k(kk); %lo faccio su più righe perchè è più chiaro
    fprintf([mat2str(MFCCsRate(kk)),'\n'])
end
[a,b]=max(MFCCsRate(:,1)); %restituisce valore massimo e indice
fprintf('----------kNN results using MFCCs----------\n')
fprintf(['max recognition rate: ',mat2str(a), '\n'])
fprintf(['obtained with: ',mat2str(k(b)),' nearest neighbours\n'])

%ora con le CHROMA
fprintf('CHROMA kNN\n');   waitbar(0.52,first_wait_bar,'kNN training with CHROMA features');
ChromaRate = zeros(length(k),3);
for kk=1:length(k)
    fprintf(['kNN... with number of neighbours: ',mat2str(k(kk)), ' recognition rate: '])
    Mdl = fitcknn(all_train_chroma,all_labels_chroma','NumNeighbors',k(kk));
    %test del kNN
    kNN_predicted_label = predict(Mdl,all_test_chroma);
    %misura della performance
    correct = 0;
    for i=1:length(kNN_predicted_label)
        if kNN_predicted_label(i)==ground_truth_chroma(i)
            correct=correct+1;            
        end
    end
    ChromaRate(kk,1) = (correct/length(kNN_predicted_label))*100;
    ChromaRate(kk,2) = 2;
    ChromaRate(kk,3) = k(kk);
    fprintf([mat2str(ChromaRate(kk)),'\n'])
end
[a,b]=max(ChromaRate(:,1));
fprintf('----------kNN results using CHROMA----------\n')
fprintf(['max recognition rate: ',mat2str(a),'\n'])
fprintf(['obtained with: ',mat2str(k(b)),' nearest neighbours\n'])

%ora con tutto
fprintf('Both kNN\n');   waitbar(0.55,first_wait_bar,'kNN training with both MFCCs and CHROMA features');
BothRate = zeros(length(k),3);
for kk=1:length(k)
    fprintf(['kNN... with number of neighbours: ',mat2str(k(kk)), ' recognition rate: '])
    Mdl = fitcknn(all_train_both,all_labels_both','NumNeighbors',k(kk));
    %test del kNN
    kNN_predicted_label = predict(Mdl,all_test_both);
    %misura della performance
    correct = 0;
    for i=1:length(kNN_predicted_label)
        if kNN_predicted_label(i)==ground_truth_both(i)
            correct=correct+1;            
        end
    end
    BothRate(kk,1) = (correct/length(kNN_predicted_label))*100;
    BothRate(kk,2) = 3;
    BothRate(kk,3) = k(kk);
    fprintf([mat2str(BothRate(kk)),'\n'])
end
[a,b]=max(BothRate(:,1));
fprintf('----------kNN results using both MFCCs and CHROMA----------\n')
fprintf(['max recognition rate: ',mat2str(a),'\n'])
fprintf(['obtained with: ',mat2str(k(b)),' nearest neighbours\n'])
%trovare classificatore migliore
fprintf('----------FINAL RESULTS----------\n')
kNN_total_results = [MFCCsRate; ChromaRate; BothRate];
%costituisce matrice con:
%percentuale riconoscimento | tipo di kNN | numero di vicini (k)
%trovo il migliore
[~,max_index] = max(kNN_total_results(:,1));
%faccio il train in base al miglior risultato
%trovo miglior train e labels
if kNN_total_results(max_index,2) == 1 %vuol dire che con gli MFCCs si ha il miglior risultato
    fprintf(['kNN works better by using MFCCs with: ',mat2str(kNN_total_results(max_index,3)),' neighbours, with a recognition rate of: ',mat2str(kNN_total_results(max_index,1)),'\n'])
    final_Mdl = fitcknn(all_train_MFCCs,all_labels_MFCCs','NumNeighbors',kNN_total_results(max_index,3));
    final_kNN_predicted_label = predict(final_Mdl,all_test_MFCCs);
    %confusion matrix
    figure()
    C = confusionmat(ground_truth_MFCCs, final_kNN_predicted_label);
    cm = confusionchart(C, {'electronic'  'metal' 'pop'}, 'Title', ['kNN with MFCCs using: ',mat2str(kNN_total_results(max_index,3)),' neighbours'], 'RowSummary', 'row-normalized');
elseif kNN_total_results(max_index,2) == 2 %vuol dire che con il CHROMA si ha il miglior risultato
    fprintf(['kNN works better by using CHROMA with: ',mat2str(kNN_total_results(max_index,3)),' neighbours, with a recognition rate of: ',mat2str(kNN_total_results(max_index,1)),'\n'])
    final_Mdl = fitcknn(all_train_chroma,all_labels_chroma','NumNeighbors',kNN_total_results(max_index,3));
    final_kNN_predicted_label = predict(final_Mdl,all_test_chroma);
    %confusion matrix
    figure()
    C = confusionmat(ground_truth_chroma, final_kNN_predicted_label);
    cm = confusionchart(C, {'electronic'  'metal' 'pop'}, 'Title', ['kNN with CHROMA using: ',mat2str(kNN_total_results(max_index,3)),' neighbours'], 'RowSummary', 'row-normalized');
elseif kNN_total_results(max_index,2) == 3 %vuol dire che con entrambe si ha il miglior risultato
    fprintf(['kNN works better by using both MFCCs and CHROMA with: ',mat2str(kNN_total_results(max_index,3)),' neighbours, with a recognition rate of: ',mat2str(kNN_total_results(max_index,1)),'\n'])
    final_Mdl = fitcknn(all_train_both,all_labels_both','NumNeighbors',kNN_total_results(max_index,3));
    final_kNN_predicted_label = predict(final_Mdl,all_test_both);
    %confusion matrix
    figure()
    C = confusionmat(ground_truth_both, final_kNN_predicted_label);
    cm = confusionchart(C, {'electronic'  'metal' 'pop'}, 'Title', ['kNN with both MFCCs and CHROMA using: ',mat2str(kNN_total_results(max_index,3)),' neighbours'], 'RowSummary', 'row-normalized');
end

%ora faccio il tutto ma con il DT
%DT usando gli MFCCS
fprintf('\n\nnow training with DT model\nMFCCs DT\n'); waitbar(0.59,first_wait_bar,'DT training with MFCCs features');
DTRate = zeros(3,1);
model_tree = fitctree(all_train_MFCCs,all_labels_MFCCs);
DT_predicted_label = predict(model_tree,all_test_MFCCs);
correct = 0;
for i=1:length(DT_predicted_label)
    if DT_predicted_label(i)==ground_truth_MFCCs(i)
            correct=correct+1;            
    end
end
DTRate(1) = (correct/length(DT_predicted_label))*100;
fprintf(['----------DT results using MFCCs----------\nMFCCs DT recognition rate: ',mat2str(DTRate(1)),'\n'])
%DT usando chroma
fprintf('CHROMA DT\n');   waitbar(0.63,first_wait_bar,'DT training with CHROMA features');
model_tree = fitctree(all_train_chroma,all_labels_chroma);
DT_predicted_label = predict(model_tree,all_test_chroma);
correct = 0;
for i=1:length(DT_predicted_label)
    if DT_predicted_label(i)==ground_truth_chroma(i)
            correct=correct+1;            
    end
end
DTRate(2) = (correct/length(DT_predicted_label))*100;
fprintf(['----------DT results using CHROMA----------\nCHROMA DT recognition rate: ',mat2str(DTRate(2)),'\n'])
%ora di entrambi MFCCs + CHROMA
fprintf('Both DT\n');   waitbar(0.67,first_wait_bar,'DT training with both MFCCs and CHROMA features');
model_tree = fitctree(all_train_both,all_labels_both);
DT_predicted_label = predict(model_tree,all_test_both);
correct = 0;
for i=1:length(DT_predicted_label)
    if DT_predicted_label(i)==ground_truth_both(i)
            correct=correct+1;            
    end
end
DTRate(3) = (correct/length(DT_predicted_label))*100;
fprintf(['----------DT results using both MFCCs and CHROMA----------\nBoth DT recognition rate: ',mat2str(DTRate(3)),'\n'])
%trovo il migliore
fprintf('----------FINAL RESULTS----------\n')
[~,DT_max_index] = max(DTRate);
if DT_max_index == 1
    fprintf(['DT works better by using MFCCs, with a recognition rate of: ', mat2str(DTRate(DT_max_index)),'\n'])
    model_tree = fitctree(all_train_MFCCs,all_labels_MFCCs);
    DT_predicted_label = predict(model_tree,all_test_MFCCs);
    figure()
    C = confusionmat(ground_truth_MFCCs, DT_predicted_label);
    cm = confusionchart(C, {'electronic'  'metal' 'pop'}, 'Title', 'DT with MFCCs', 'RowSummary', 'row-normalized');
elseif DT_max_index == 2
    fprintf(['DT works better by using CHROMA, with a recognition rate of: ', mat2str(DTRate(DT_max_index)),'\n'])
    model_tree = fitctree(all_train_MFCCs,all_labels_chroma);
    DT_predicted_label = predict(model_tree,all_test_chroma);
    figure()
    C = confusionmat(ground_truth_chroma, DT_predicted_label);
    cm = confusionchart(C, {'electronic'  'metal' 'pop'}, 'Title', 'DT with CHROMA', 'RowSummary', 'row-normalized');
elseif DT_max_index == 3
    fprintf(['DT works better by using both MFCCs and CHROMA, with a recognition rate of: ', mat2str(DTRate(DT_max_index)),'\n'])
    model_tree = fitctree(all_train_MFCCs,all_labels_MFCCs);
    DT_predicted_label = predict(model_tree,all_test_MFCCs);
    figure()
    C = confusionmat(ground_truth_both, DT_predicted_label);
    cm = confusionchart(C, {'electronic'  'metal' 'pop'}, 'Title', 'DT with both MFCCs and CHROMA', 'RowSummary', 'row-normalized');
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%creo file rumore, se non esiste un percorso per contenerli lo creo
fprintf('\ncreating noisy file\n'); waitbar(0.70,first_wait_bar,'creating electronic noisy files');
create_noisy_data(testElectronicPath,'electronic_test_noisy','mp3',5); waitbar(0.74,first_wait_bar,'creating metal noisy files');
create_noisy_data(testMetalPath,'metal_test_noisy','mp3',5);  waitbar(0.77,first_wait_bar,'creating pop noisy files');
create_noisy_data(testPopPath,'pop_test_noisy','mp3',5);

%path con i file rumorosi
testElectronicPathNoisy = [pwd,'\electronic_test_noisy\'];
testMetalPathNoisy = [pwd, '\metal_test_noisy\'];
testPopPathNoisy = [pwd,'\pop_test_noisy\'];

fprintf('extracting TEST Features of noisy files: '); waitbar(0.81,first_wait_bar,'extracting MFCCs test features of noisy files');
%inizio ad estrarre gli MFCCs per il test sui file con rumore
%SOVRASCRIVO SU TUTTE LE VARIABILI DEI TEST DI PRIMA --> NON MI SERVONO PIU'
test_electronic_features_MFCCs = extract_from_path(testElectronicPathNoisy,'mp3',windowLength,stepLength);
test_metal_features_MFCCs = extract_from_path(testMetalPathNoisy,'mp3',windowLength,stepLength);
test_pop_features_MFCCs = extract_from_path(testPopPathNoisy,'mp3',windowLength,stepLength);
%creo le label
testElectronicLabelMFCCs = repmat(1,length(test_electronic_features_MFCCs),1);
testMetalLabelMFCCs = repmat(2,length(test_metal_features_MFCCs),1);
testPopLabelMFCCs = repmat(3,length(test_pop_features_MFCCs),1);
%concateno le features
all_test_MFCCs = [test_electronic_features_MFCCs test_metal_features_MFCCs test_pop_features_MFCCs];
%concateno le labels in quello che sarà il ground truth
ground_truth_MFCCs = [testElectronicLabelMFCCs; testMetalLabelMFCCs; testPopLabelMFCCs];

fprintf('MFFCs ✓ ');  waitbar(0.85,first_wait_bar,'extracting CHROMA test features of noisy files');
%ora estraggo le features chroma per il test sui file con rumore
test_electronic_features_chroma = extract_from_path_chroma(testElectronicPathNoisy,'mp3',windowLength,stepLength);
test_metal_features_chroma = extract_from_path_chroma(testMetalPathNoisy,'mp3',windowLength,stepLength);
test_pop_features_chroma = extract_from_path_chroma(testPopPathNoisy,'mp3',windowLength,stepLength);
%creo le label
testElectronicLabelChroma = repmat(1,length(test_electronic_features_chroma),1);
testMetalLabelChroma = repmat(2,length(test_metal_features_chroma),1);
testPopLabelChroma = repmat(3,length(test_pop_features_chroma),1);
%concateno le features
all_test_chroma = [test_electronic_features_chroma test_metal_features_chroma test_pop_features_chroma];
%concateno le labels in quello che sarà il ground truth
ground_truth_chroma = [testElectronicLabelChroma; testMetalLabelChroma; testPopLabelChroma];
fprintf('CHROMA ✓\n');  waitbar(0.88,first_wait_bar,'test features normalization');

%ora creo gli array e matrici che uniscono le features MFCCs e CHROMA per il test
all_test_both = [all_test_MFCCs; all_test_chroma];
%anche qua, i ground truth tra MFCCs e CHROMA sono uguali, ne scelgo uno a caso tra i due
ground_truth_both = ground_truth_MFCCs;

%faccio normalizzazione dei test
%per MFCCs
all_test_MFCCs = all_test_MFCCs';
all_test_MFCCs =  (all_test_MFCCs - repmat(mn_MFCCs,size(all_test_MFCCs,1),1))./repmat(st_MFCCs,size(all_test_MFCCs,1),1);
%per CHROMA
all_test_chroma = all_test_chroma';
all_test_chroma =  (all_test_chroma - repmat(mn_chroma,size(all_test_chroma,1),1))./repmat(st_chroma,size(all_test_chroma,1),1);
%per entrambi
all_test_both = all_test_both';
all_test_both =  (all_test_both - repmat(mn_both,size(all_test_both,1),1))./repmat(st_both,size(all_test_both,1),1);

%faccio kNN sul miglior tipo e miglior valore di k
fprintf('\nnow using previous best kNN with noisy test data\n'); waitbar(0.92,first_wait_bar,'now using previous best kNN with noisy test data');
if kNN_total_results(max_index,2) == 1 %voleva che con gli MFCCs si ha il miglior risultato
    fprintf(['kNN worked better by using MFCCs with: ',mat2str(kNN_total_results(max_index,3)),' neighbours, with a recognition rate of: ',mat2str(kNN_total_results(max_index,1)),'\n'])
    %final_Mdl uguale a quello di prima... anche se out of scope (era 
    %innestato in un blocco if then else), matlab permette di riutilizzarlo 
    %(lo tiene salvato nel workspace), io per sicurezza lo ricalcolo
    final_Mdl = fitcknn(all_train_MFCCs,all_labels_MFCCs','NumNeighbors',kNN_total_results(max_index,3));
    final_kNN_predicted_label = predict(final_Mdl,all_test_MFCCs);
    %troviamo nuova percentuale di correttezza
    correct = 0;
    for i=1:length(final_kNN_predicted_label)
        if final_kNN_predicted_label(i)==ground_truth_MFCCs(i)
               correct=correct+1;            
        end
    end
    fprintf(['recognition rate with noise now: ', mat2str((correct/length(final_kNN_predicted_label))*100),'\n'])
    %confusion matrix
    figure()
    C = confusionmat(ground_truth_MFCCs, final_kNN_predicted_label);
    cm = confusionchart(C, {'electronic'  'metal' 'pop'}, 'Title', ['kNN with MFCCs using: ',mat2str(kNN_total_results(max_index,3)),' neighbours and noisy test data'], 'RowSummary', 'row-normalized');
elseif kNN_total_results(max_index,2) == 2 %voleva dire che con il CHROMA si ha il miglior risultato
    fprintf(['kNN worked better by using CHROMA with: ',mat2str(kNN_total_results(max_index,3)),' neighbours, with a recognition rate of: ',mat2str(kNN_total_results(max_index,1)),'\n'])
    final_Mdl = fitcknn(all_train_chroma,all_labels_chroma','NumNeighbors',kNN_total_results(max_index,3));
    final_kNN_predicted_label = predict(final_Mdl,all_test_chroma);
    %troviamo nuova percentuale di correttezza
    correct = 0;
    for i=1:length(final_kNN_predicted_label)
        if final_kNN_predicted_label(i)==ground_truth_MFCCs(i)
               correct=correct+1;            
        end
    end
    fprintf(['recognition rate with noise now: ', mat2str((correct/length(final_kNN_predicted_label))*100),'\n'])
    %confusion matrix
    figure()
    C = confusionmat(ground_truth_chroma, final_kNN_predicted_label);
    cm = confusionchart(C, {'electronic'  'metal' 'pop'}, 'Title', ['kNN with CHROMA using: ',mat2str(kNN_total_results(max_index,3)),' neighbours and noisy test data'], 'RowSummary', 'row-normalized');
elseif kNN_total_results(max_index,2) == 3 %vuol dire che con entrambe si ha il miglior risultato
    fprintf(['kNN worked better by using both MFCCs and CHROMA with: ',mat2str(kNN_total_results(max_index,3)),' neighbours, with a recognition rate of: ',mat2str(kNN_total_results(max_index,1)),'\n'])
    final_Mdl = fitcknn(all_train_both,all_labels_both','NumNeighbors',kNN_total_results(max_index,3));
    final_kNN_predicted_label = predict(final_Mdl,all_test_both);
    %troviamo nuova percentuale di correttezza
    correct = 0;
    for i=1:length(final_kNN_predicted_label)
        if final_kNN_predicted_label(i)==ground_truth_MFCCs(i)
               correct=correct+1;            
        end
    end
    fprintf(['recognition rate with noise now: ', mat2str((correct/length(final_kNN_predicted_label))*100),'\n'])
    %confusion matrix
    figure()
    C = confusionmat(ground_truth_both, final_kNN_predicted_label);
    cm = confusionchart(C, {'electronic'  'metal' 'pop'}, 'Title', ['kNN with both MFCCs and CHROMA using: ',mat2str(kNN_total_results(max_index,3)),' neighbours and noisy test data'], 'RowSummary', 'row-normalized');
end

%faccio DT sul miglior tipo di prima
fprintf('\nnow using previous best DT with noisy test data\n'); waitbar(0.96,first_wait_bar,'now using previous best DT with noisy test data');
if DT_max_index == 1 %voleva dire che il DT migliore era con gli MFCCs
    fprintf(['DT worked better by using MFCCs, with a recognition rate of: ', mat2str(DTRate(DT_max_index)),'\n'])
    %model_tree uguale a quello di prima... anche se out of scope (era 
    %innestato in un blocco if then else), matlab permette di riutilizzarlo 
    %(lo tiene salvato nel workspace), io per sicurezza lo ricalcolo
    model_tree = fitctree(all_train_MFCCs,all_labels_MFCCs);
    DT_predicted_label = predict(model_tree,all_test_MFCCs);
    %troviamo nuova percentuale di correttezza
    correct = 0;
    for i=1:length(DT_predicted_label)
        if DT_predicted_label(i)==ground_truth_MFCCs(i)
                correct=correct+1;            
        end
    end
    fprintf(['recognition rate with noise now: ', mat2str((correct/length(DT_predicted_label))*100),'\n'])
    figure()
    C = confusionmat(ground_truth_MFCCs, DT_predicted_label);
    cm = confusionchart(C, {'electronic'  'metal' 'pop'}, 'Title', 'DT with MFCCs and noisy test data', 'RowSummary', 'row-normalized');
elseif DT_max_index == 2 %voleva dire che il DT migliore era con gli MFCCs
    fprintf(['DT worked better by using CHROMA, with a recognition rate of: ', mat2str(DTRate(DT_max_index)),'\n'])
    model_tree = fitctree(all_train_MFCCs,all_labels_chroma);
    DT_predicted_label = predict(model_tree,all_test_chroma);
    %troviamo nuova percentuale di correttezza
    correct = 0;
    for i=1:length(DT_predicted_label)
        if DT_predicted_label(i)==ground_truth_chroma(i)
                correct=correct+1;            
        end
    end
    fprintf(['recognition rate with noise now: ', mat2str((correct/length(DT_predicted_label))*100),'\n'])
    figure()
    C = confusionmat(ground_truth_chroma, DT_predicted_label);
    cm = confusionchart(C, {'electronic'  'metal' 'pop'}, 'Title', 'DT with CHROMA and noisy test data', 'RowSummary', 'row-normalized');
elseif DT_max_index == 3 %voleva dire che il DT migliore era con gli MFCCs
    fprintf(['DT worked better by using both MFCCs and CHROMA, with a recognition rate of: ', mat2str(DTRate(DT_max_index)),'\n'])
    model_tree = fitctree(all_train_MFCCs,all_labels_MFCCs);
    DT_predicted_label = predict(model_tree,all_test_MFCCs);
    %troviamo nuova percentuale di correttezza
    correct = 0;
    for i=1:length(DT_predicted_label)
        if DT_predicted_label(i)==ground_truth_both(i)
                correct=correct+1;            
        end
    end
    fprintf(['recognition rate with noise now: ', mat2str((correct/length(DT_predicted_label))*100),'\n'])
    figure()
    C = confusionmat(ground_truth_both, DT_predicted_label);
    cm = confusionchart(C, {'electronic'  'metal' 'pop'}, 'Title', 'DT with both MFCCs and CHROMA and noisy test data', 'RowSummary', 'row-normalized');
end

waitbar(1,first_wait_bar,''); close(first_wait_bar);
fprintf([newline, 'the code took ', mat2str(toc), ' seconds\n'])



