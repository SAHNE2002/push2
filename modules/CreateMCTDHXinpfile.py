import re
from pathlib import Path
import numpy as np

def format_d(val: float) -> str:
    return f"{val:.6f}d0"

def modify_mctdhx_input(morb, npar, ndvr,L_initial,L,bpg,t_final,V0,V1,g,phi,omega,PT,overwrite_pot_params,xlambda_0,template_path="blankMCTDHX.inp", name="MCTDHX.inp"):
                       
    """
    Reads the template_path file and creates a new file under 'name' where all the respective values have been replaced 
    """
    if overwrite_pot_params:
        parameter1= V0
        parameter2= morb*np.pi/L
        parameter3= V1
        parameter4= morb*np.pi*g/L
        parameter5= L_initial+L
        parameter6= L_initial
        parameter7=phi
        parameter8=omega
    
    text = Path(template_path).read_text()

    # Morb
    text = re.sub(
        r'(?m)^(\s*Morb\s*=\s*)(\S+)',
        lambda m: f"{m.group(1)}{morb}",
        text
    )

    # Npar
    text = re.sub(
        r'(?m)^(\s*Npar\s*=\s*)(\S+)',
        lambda m: f"{m.group(1)}{npar}",
        text
    )
    if xlambda_0 == False:
        if PT=='FER':
            text = re.sub(
                r'(?m)^(\s*xlambda_0\s*=\s*)(\S+)',
                lambda m: f"{m.group(1)}{0.5}",
                text
            )
        
        if PT=='BOS':
            K_0=0.5/(npar-1)#According to Paolos lecture notes ref [67]
            text = re.sub(
                r'(?m)^(\s*xlambda_0\s*=\s*)(\S+)',
                lambda m: f"{m.group(1)}{K_0}",
                text
            )
    else: 
        text = re.sub(
                r'(?m)^(\s*xlambda_0\s*=\s*)(\S+)',
                lambda m: f"{m.group(1)}{xlambda_0}",
                text
            )

    # NDVR_X, NDVR_Y, NDVR_Z – alle auf denselben Wert 'ndvr'
    text = re.sub(
        rf'(?m)^(\s*NDVR_X\s*=\s*)(\S+)',
        lambda m, v=ndvr: f"{m.group(1)}{v}",
        text
    )

    # x_initial
    text = re.sub(
        r'(?m)^(\s*x_initial\s*=\s*)(\S+)',
        lambda m: f"{m.group(1)}{format_d(L_initial-bpg)}",
        text
    )

    # x_final
    text = re.sub(
        r'(?m)^(\s*x_final\s*=\s*)(\S+)',
        lambda m: f"{m.group(1)}{format_d(L_initial+L+bpg)}",
        text
    )

    # Time_Final
    text = re.sub(
        r'(?m)^(\s*Time_Final\s*=\s*)(\S+)',
        lambda m: f"{m.group(1)}{format_d(t_final)}",
        text
    )

    #Particle type
    text = re.sub(
        r'(?m)^(\s*JOB_TYPE\s*=\s*)(\S+)',
        lambda m: "JOB_TYPE = '"+PT+"'",
        text
    )

    #The seven Parameters of the Potential
    if overwrite_pot_params:
        text = re.sub(
            r'(?m)^(\s*parameter1\s*=\s*)(\S+)',
            lambda m: f"{m.group(1)}{format_d(parameter1)}",
            text
        )
        
        text = re.sub(
            r'(?m)^(\s*parameter2\s*=\s*)(\S+)',
            lambda m: f"{m.group(1)}{format_d(parameter2)}",
            text
        )
        
        text = re.sub(
            r'(?m)^(\s*parameter3\s*=\s*)(\S+)',
            lambda m: f"{m.group(1)}{format_d(parameter3)}",
            text
        )
        
        text = re.sub(
            r'(?m)^(\s*parameter4\s*=\s*)(\S+)',
            lambda m: f"{m.group(1)}{format_d(parameter4)}",
            text
        )
        
        text = re.sub(
            r'(?m)^(\s*parameter5\s*=\s*)(\S+)',
            lambda m: f"{m.group(1)}{format_d(parameter5)}",
            text
        )
        
        text = re.sub(
            r'(?m)^(\s*parameter6\s*=\s*)(\S+)',
            lambda m: f"{m.group(1)}{format_d(parameter6)}",
            text
        )
        
        text = re.sub(
            r'(?m)^(\s*parameter7\s*=\s*)(\S+)',
            lambda m: f"{m.group(1)}{format_d(parameter7)}",
            text
        )
        
        text = re.sub(
            r'(?m)^(\s*parameter8\s*=\s*)(\S+)',
            lambda m: f"{m.group(1)}{format_d(parameter8)}",
            text
        )
    

    #Write new file
    Path(name).write_text(text)

def modify_mctdhx_input_nonlin(morb, npar, ndvr,L_initial,L,bpg,t_final,V0,V1,g,phi_opt,T_total,dphi,n_pow,PT,overwrite_pot_params,xlambda_0,template_path="blankMCTDHX.inp", name="MCTDHX.inp"):
                       
    """
    Reads the template_path file and creates a new file under 'name' where all the respective values have been replaced 
    """
    if overwrite_pot_params:
        parameter1= V0
        parameter2= morb*np.pi/L
        parameter3= V1
        parameter4= morb*np.pi*g/L
        parameter5= L_initial+L
        parameter6= L_initial
        parameter7=phi_opt
        parameter8=T_total
        parameter9=dphi
        parameter10=int(n_pow)
    
    text = Path(template_path).read_text()

    # Morb
    text = re.sub(
        r'(?m)^(\s*Morb\s*=\s*)(\S+)',
        lambda m: f"{m.group(1)}{morb}",
        text
    )

    # Npar
    text = re.sub(
        r'(?m)^(\s*Npar\s*=\s*)(\S+)',
        lambda m: f"{m.group(1)}{npar}",
        text
    )
    if xlambda_0 == False:
        if PT=='FER':
            text = re.sub(
                r'(?m)^(\s*xlambda_0\s*=\s*)(\S+)',
                lambda m: f"{m.group(1)}{0.5}",
                text
            )
        
        if PT=='BOS':
            K_0=0.5/(npar-1)#According to Paolos lecture notes ref [67]
            text = re.sub(
                r'(?m)^(\s*xlambda_0\s*=\s*)(\S+)',
                lambda m: f"{m.group(1)}{K_0}",
                text
            )
    else: 
        text = re.sub(
                r'(?m)^(\s*xlambda_0\s*=\s*)(\S+)',
                lambda m: f"{m.group(1)}{xlambda_0}",
                text
            )

    # NDVR_X, NDVR_Y, NDVR_Z – alle auf denselben Wert 'ndvr'
    text = re.sub(
        rf'(?m)^(\s*NDVR_X\s*=\s*)(\S+)',
        lambda m, v=ndvr: f"{m.group(1)}{v}",
        text
    )

    # x_initial
    text = re.sub(
        r'(?m)^(\s*x_initial\s*=\s*)(\S+)',
        lambda m: f"{m.group(1)}{format_d(L_initial-bpg)}",
        text
    )

    # x_final
    text = re.sub(
        r'(?m)^(\s*x_final\s*=\s*)(\S+)',
        lambda m: f"{m.group(1)}{format_d(L_initial+L+bpg)}",
        text
    )

    # Time_Final
    text = re.sub(
        r'(?m)^(\s*Time_Final\s*=\s*)(\S+)',
        lambda m: f"{m.group(1)}{format_d(t_final)}",
        text
    )

    #Particle type
    text = re.sub(
        r'(?m)^(\s*JOB_TYPE\s*=\s*)(\S+)',
        lambda m: "JOB_TYPE = '"+PT+"'",
        text
    )

    #The seven Parameters of the Potential
    if overwrite_pot_params:
        text = re.sub(
            r'(?m)^(\s*parameter1\s*=\s*)(\S+)',
            lambda m: f"{m.group(1)}{format_d(parameter1)}",
            text
        )
        
        text = re.sub(
            r'(?m)^(\s*parameter2\s*=\s*)(\S+)',
            lambda m: f"{m.group(1)}{format_d(parameter2)}",
            text
        )
        
        text = re.sub(
            r'(?m)^(\s*parameter3\s*=\s*)(\S+)',
            lambda m: f"{m.group(1)}{format_d(parameter3)}",
            text
        )
        
        text = re.sub(
            r'(?m)^(\s*parameter4\s*=\s*)(\S+)',
            lambda m: f"{m.group(1)}{format_d(parameter4)}",
            text
        )
        
        text = re.sub(
            r'(?m)^(\s*parameter5\s*=\s*)(\S+)',
            lambda m: f"{m.group(1)}{format_d(parameter5)}",
            text
        )
        
        text = re.sub(
            r'(?m)^(\s*parameter6\s*=\s*)(\S+)',
            lambda m: f"{m.group(1)}{format_d(parameter6)}",
            text
        )
        
        text = re.sub(
            r'(?m)^(\s*parameter7\s*=\s*)(\S+)',
            lambda m: f"{m.group(1)}{format_d(parameter7)}",
            text
        )
        
        text = re.sub(
            r'(?m)^(\s*parameter8\s*=\s*)(\S+)',
            lambda m: f"{m.group(1)}{format_d(parameter8)}",
            text
        )
        text = re.sub(
            r'(?m)^(\s*parameter9\s*=\s*)(\S+)',
            lambda m: f"{m.group(1)}{format_d(parameter9)}",
            text
        )
        text = re.sub(
            r'(?m)^(\s*parameter10\s*=\s*)(\S+)',
            lambda m: f"{m.group(1)}{format_d(parameter10)}",
            text
        )
    

    #Write new file
    Path(name).write_text(text)
    


