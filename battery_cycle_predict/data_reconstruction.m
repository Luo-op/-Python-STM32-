clc;
clear;
load('NASA_original_battery_data\B0006');
j = 0;  
z = 0;
k = 0;
flag = 0;         
flag_discharge = 0;
B0006_SoH_1 = [];  
B0006_Charge_Current_Time = [];
B0006_Current_Voltage_Time = [];
B0006_Resistant = [];
B0006_Capasity = [];  

for i=1:length(B0006.cycle)
     cycle_type = B0006.cycle(i).type;
     if i < length(B0006.cycle)
        cycle_type_1 = B0006.cycle(i+1).type;
        value_3 = strcmp(cycle_type_1, 'discharge');
     else
        value_3 = false;
     end
     data_type = 'charge';
     data_type_1 = 'discharge';
     data_type_2 = 'impedance';
     value = strcmp(cycle_type, data_type);                       
     value_1 = strcmp(cycle_type, data_type_1);  
     value_2 = strcmp(cycle_type, data_type_2);
     
     if value && flag == 0
       j = j + 1;  
       flag = 1;
       B0006_Current_charge = B0006.cycle(i).data.Current_measured;  
       B0006_Voltage_charge = B0006.cycle(i).data.Voltage_measured;
       B0006_Current_Data_Time = B0006.cycle(i).data.Time;
       [m,n] = size(B0006_Current_charge);
       [x,y] = size(B0006_Voltage_charge);
       
       for p=3:n
           if  B0006_Current_charge(:,p) < 1.49
               B0006_Current_charge_Time = B0006_Current_Data_Time(:,p);
               break;
           end
       end
       
       for q=3:y
            if  B0006_Voltage_charge(:,q) > 4.2           
                B0006_Voltage_charge_Time = B0006_Current_Data_Time(:,q-1);
               break;
           end
       end
       
       B0006_Charge_Current_Time(j,:) = B0006_Current_charge_Time; 
       B0006_Current_Voltage_Time(j,:) = B0006_Current_charge_Time;
       k = k + 1;  
       B0006_Resistant(k,:) = NaN;
     elseif value && flag == 1
         if j > 0
             B0006_Charge_Current_Time(j,:) = NaN; 
             B0006_Current_Voltage_Time(j,:) = NaN;
         end
     end
   
     if value_1 
         if flag_discharge == 0  
             z = z + 1;
             B0006_Cap = B0006.cycle(i).data.Capacity;
             B0006_Capasity(z,:) = B0006_Cap;
             if z == 1  
                 B0006_Init_Cap = B0006_Cap;  
                 B0006_SoH_1(z) = 1;  
             else 
                 B0006_SoH_1(z) = B0006_Cap / B0006_Init_Cap;
             end
             flag = 0;  
             flag_discharge = 1; 
         else  
             B0006_Capasity(z,:) = B0006_Capasity(z,:);  
         end
     else
         flag_discharge = 0; 
     end


     if value_2 && value_3
         B0006_re = B0006.cycle(i).data.Re;
         B0006_Resistant(k,:) = B0006_re;  
     end
     
end
B0006_SoH = B0006_SoH_1';  


index = (0 : length(B0006_Capasity)-1)';  

result_table = array2table( ...
    [index, (1:length(B0006_Capasity))', B0006_Capasity, B0006_SoH, B0006_Resistant, B0006_Charge_Current_Time, B0006_Current_Voltage_Time], ...
    'VariableNames', {'index', 'cycle', 'capacity', 'SoH', 'resistance', 'CCCT', 'CVCT'} ...
);  

writetable(result_table, 'D:\pycharm\pyprojects\battery_cycle_predict\train_data\B0006_A.csv');  