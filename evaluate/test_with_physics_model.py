from test_single_unified_model import main


if __name__ == "__main__":
    main(
        default_model="best_unified_pinn_model11.pth",
        default_output="with_physics_model_metrics.csv",
        model_label="With physics constraint",
    )
