float x = (float)((uint16_t)(data.x>>8 | data.x<<8))/20480 - 0.8; // -0.8->0.8
            float y = 1.0 - (float)((uint16_t)(data.y>>8 | data.y<<8))/32768; // 1->0

            // printf("x: %f\ty: %f\n", x, y);

            float dZ = y - L1;
            float thetaT = atanf(dZ/wallDistance);

            // float theta1 = atanf(x/wallDistance) * 180/M_PI + 83; // between -7 and 173
            // float theta2 = -(M_PI_2 - thetaT) * 180/M_PI + 83; // between -7 and 173
            // float theta3 = (M_PI_2 - atanf((dZ - L3*sin(thetaT))/(sqrtf(wallDistance2+x*x) + L3*cosf(thetaT))) - theta2) * 180/M_PI + 85; // between -5 and 175
            float theta1 = atanf(x/wallDistance); // between -7 and 173
            float theta2 = -(M_PI_2 - thetaT); // between -7 and 173
            float theta3 = (M_PI_2 - atanf((dZ - L3*sinf(thetaT))/(sqrtf(wallDistance2 + x*x) + L3*cosf(thetaT))) - theta2); // between -5 and 175

            theta1 = theta1 * conversion + 83;
            theta2 = -theta2 * conversion + 83;
            theta3 = theta3 * conversion + 85;
            
            printf("Val1: %f, val2: %f, val3: %f\t\t", theta1, theta2, theta3);
            
            theta3=theta3-100;
            if (theta1 < -7) {
                theta1 = -7;
            } else if (theta1 > 173) {
                theta1 = 173;
            }
            if (theta2 < -7) {
                theta2 = -7;
            } else if (theta2 > 173) {
                theta2 = 173;
            }
            if (theta3 < -5) {
                theta3 = -5;
            } else if (theta3 > 175) {
                theta3 = 175;
            }

            theta1=180-theta1;
            // theta3=theta2-15;

            // printf("1: %f\t2: %f\t3: %f\n", theta1, theta2, theta3);
            uint32_t value1 = (uint32_t)((theta1 / 180) * (MAX_PWM - MIN_PWM)) + MIN_PWM;
            uint32_t value2 = (uint32_t)((theta2 / 180) * (MAX_PWM - MIN_PWM)) + MIN_PWM;
            uint32_t value3 = (uint32_t)((theta3 / 180) * (MAX_PWM - MIN_PWM)) + MIN_PWM;
            *(uint32_t *)servo_addr = value1;
            *(uint32_t *)(servo_addr + 1) = value2;
            *(uint32_t *)(servo_addr + 2) = value3;

            printf("Val1: %d, val2: %d, val3: %d\n", value1, value2, value3);